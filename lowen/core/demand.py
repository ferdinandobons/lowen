"""Experimental single-layer prompt admission for exact-size expert slots."""


def reserve_layer(engine, need):
    """Reserve all missing slots after the first read has been accepted."""
    if (not need or len(engine.inflight) != 1 or engine.dying or not engine.exact_slots or engine.slot_pool
            or engine.slab is not None or not engine.zc or engine.decoding):
        return 0
    key = next(iter(engine.inflight))
    if key not in need or key in engine.cache:
        return 0
    charge = engine._slot_bytes(key)
    if charge * len(need) > engine.budget or any(k[0] != key[0] for k in need):
        return 0
    missing = sum(k not in engine.cache for k in need)
    if not missing:
        return 0
    deficit = engine.cache_bytes + charge * missing - engine.budget
    if deficit <= 0:
        return 0
    protected = set(need)
    victims = []
    try:
        while deficit > 0:
            victim = engine._victim(protected)
            if victim is None:
                # The first read owns its buffer, but no resident has been evicted.
                engine.lfu.rebuild(engine.cache)
                return 0
            protected.add(victim)
            victims.append(victim)
            deficit -= engine.sizes[victim]
        for victim in victims:
            engine._evict(victim)
    except BaseException as original:
        # A victim can already have been popped from LFU when cancellation occurs.
        # Only surviving keys are eligible. Never reinsert a recycled buffer.
        try:
            engine.lfu.rebuild(engine.cache)
        except BaseException as recovery:
            raise original from recovery
        raise
    return len(victims)
