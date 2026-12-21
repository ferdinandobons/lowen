"""Reproduce the two ordinary prompt passes using only route counts and exact slot charges."""

from collections import Counter
from itertools import islice

from lowen.core.lfu import LfuScores


class PromptResidency:
    """Track the original LFU result while executing a pair of chunks in layer order.

    Each layer is visited just once per pass. The order of first use gives the order
    of demand insertions. Repeated uses of the same key can be counted together
    because the LFU clock stays fixed until all layers have completed a pass.
    """

    def __init__(self, initial, charges, budget, decay, *, uses=None):
        self.cache = set(initial)
        self.charges = charges
        self.budget = budget
        self.used = sum(charges[i] for i, _ in self.cache)
        self.scores = LfuScores(decay)
        self.scores.rebuild(self.cache)
        self.suffix = []
        self.visits = 0
        self.uses = uses
        self.prior_count = len(uses) if uses is not None else 0

    def _visit(self, i, counts, unrequested):
        size = self.charges[i]
        need = {(i, expert) for expert, _ in counts}
        if len(need) * size > self.budget:
            raise ValueError("A prompt layer exceeds the cache budget")
        for e, n in unrequested:
            for _ in range(n):
                self.scores.use((i, e), (i, e) in self.cache)
        # All inserts have the same size, and none of these keys can be
        # evicted during this visit. Charge the misses at once. Temporarily
        # exclude hits from membership so the heap skips them just once.
        self.used += size * len(need - self.cache)
        self.cache.difference_update(need)
        while self.used > self.budget:
            victim = self.scores.victim(self.cache.__contains__, ())
            if victim is None:
                raise RuntimeError("Missing LFU victim")
            self.cache.remove(victim)
            self.used -= self.charges[victim[0]]
        for e, n in counts:
            key = i, e
            if self.scores.t == 0:
                self.scores.score[key] = float(n)
            else:
                for _ in range(n):
                    self.scores.use(key, False)
            self.cache.add(key)
            self.scores.added(key)

    def record(self, i, by, routed=None):
        if self.visits // 2 != i or i >= len(self.charges):
            raise ValueError("Unexpected checkpoint traversal")
        counts = [(e, len(rows)) for e, (rows, _) in by.items()]
        unrequested = []
        if routed is not None and sum(n for _, n in counts) != sum(map(len, routed)):
            # A zero weight counts for LFU even when no projection is needed.
            all_uses = Counter(e for row in routed for e in row)
            counts = [(e, all_uses.pop(e)) for e in by]
            unrequested = list(all_uses.items())
        if self.visits % 2:
            self.suffix.append((counts, unrequested))
        else:
            self._visit(i, counts, unrequested)
        self.visits += 1

    def finish(self, actual_scores):
        if self.visits != 2 * len(self.charges):
            raise ValueError("Incomplete checkpoint traversal")
        # Profile insertion order breaks ties at the next preload. Prior keys
        # and new prefix keys are already in their original order. Move only
        # keys first observed in the suffix behind them, in router order.
        if self.uses is not None:
            later = [k for k in islice(self.uses, self.prior_count, None) if k not in self.scores.score]
            for key in later:
                self.uses[key] = self.uses.pop(key)
        self.scores.tick(self.cache)
        for i, (counts, unrequested) in enumerate(self.suffix):
            self._visit(i, counts, unrequested)
        if self.scores.score != actual_scores:
            raise ValueError("Different expert use counts")
        return self.cache

    def prefix_only(self, engine):
        """Undo only the uncommitted suffix. Preserve uses from earlier conversations."""
        if self.visits != 2 * len(self.charges) or self.scores.t != 0:
            raise ValueError("Expected a complete uncommitted pair")
        for i, (counts, unrequested) in enumerate(self.suffix):
            for expert, count in counts + unrequested:
                key = i, expert
                remaining = engine.uses[key] - count
                if remaining < 0:
                    raise ValueError("Missing suffix uses")
                if remaining:
                    engine.uses[key] = remaining
                else:
                    del engine.uses[key]
        # A subtraction of weighted LFU scores could lose low bits. The
        # independent prefix already has the exact scores, including zeros.
        engine.lfu.score.clear()
        engine.lfu.score.update(self.scores.score)
        return self.cache


def restore_residency(engine, target):
    """Recreate the reference key set after both branches have been materialized.

    Drop only surplus slots before queuing writes. Keep at most sixteen refills in
    flight. An exception leaves the engine's normal retry/reset path in charge of
    any outstanding readers, with no writes to the personal profile.
    """
    if engine.inflight or engine.dying or engine.prefetched or engine.low:
        raise RuntimeError("Unsettled checkpoint reads")
    charged = sum(engine._slot_bytes(key) for key in target)
    if charged > engine.budget:
        raise ValueError("Restored keys would exceed the budget")
    needed = sorted(target - engine.cache.keys())
    engine._wait_tail()
    try:
        for key in sorted(engine.cache.keys() - target):
            engine._evict(key)
        for start in range(0, len(needed), 16):
            batch = needed[start:start + 16]
            for key in batch:
                engine.submit(key)
            for key in batch:
                engine._get(key, target, refill=True)
        if (engine.cache.keys() != target or engine.cache_bytes != charged
                or engine.slot_of.keys() != target or engine.inflight):
            raise RuntimeError("Checkpoint cache repair incomplete")
    finally:
        engine.lfu.rebuild(engine.cache)
    return len(needed), sum(engine.src.nbytes(key) for key in needed)
