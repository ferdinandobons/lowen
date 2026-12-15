"""Experimental GSQ cache control. Read system totals only, never process lists."""
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
import os
import re
import sys
import threading
import time

from . import autoconfig as ac

INTERVAL = 4
GB = 1_000_000_000


@dataclass(frozen=True)
class Sample:
    available: int
    swapout: int  # cumulative bytes since boot
    pressure: int  # normal, warning, critical = 1, 2, 4


@lru_cache(maxsize=1)
def _darwin_reader():
    """Bind the same system counters as the native sidebar once per process."""
    import ctypes as c

    # mach/vm_statistics.h, through HOST_VM_INFO64_REV1_COUNT. Ask for the
    # fixed prefix only, even when running against a newer macOS SDK.
    class VMStats(c.Structure):
        _fields_ = [
            ("free_active_inactive", c.c_uint32 * 3), ("wire_count", c.c_uint32),
            ("zero_fill_through_purges", c.c_uint64 * 9),
            ("purgeable_count", c.c_uint32), ("speculative_count", c.c_uint32),
            ("decompressions", c.c_uint64), ("compressions", c.c_uint64),
            ("swapins", c.c_uint64), ("swapouts", c.c_uint64),
            ("compressor_page_count", c.c_uint32), ("throttled_count", c.c_uint32),
            ("external_page_count", c.c_uint32), ("internal_page_count", c.c_uint32),
            ("uncompressed_pages", c.c_uint64),
        ]

    page = os.sysconf("SC_PAGE_SIZE")
    if page not in (4096, 16384) or c.sizeof(VMStats) != 152:
        return None
    lib = c.CDLL("/usr/lib/libSystem.B.dylib")
    lib.mach_host_self.argtypes = []
    lib.mach_host_self.restype = c.c_uint32
    lib.host_statistics64.argtypes = [c.c_uint32, c.c_int, c.POINTER(VMStats), c.POINTER(c.c_uint32)]
    lib.mach_port_deallocate.argtypes = [c.c_uint32, c.c_uint32]
    lib.sysctlbyname.argtypes = [c.c_char_p, c.c_void_p, c.POINTER(c.c_size_t), c.c_void_p, c.c_size_t]
    task = c.c_uint32.in_dll(lib, "mach_task_self_")

    def read(total):
        vm = VMStats()
        count = c.c_uint32(c.sizeof(vm) // 4)
        host = lib.mach_host_self()
        if not host:
            return None
        try:
            if lib.host_statistics64(host, 4, c.byref(vm), c.byref(count)) or count.value * 4 != c.sizeof(vm):
                return None
        finally:
            lib.mach_port_deallocate(task.value, host)
        level = c.c_int()
        size = c.c_size_t(c.sizeof(level))
        if (lib.sysctlbyname(b"kern.memorystatus_vm_pressure_level", c.byref(level), c.byref(size), None, 0)
                or size.value != c.sizeof(level) or level.value not in (1, 2, 4)):
            return None
        pages = vm.internal_page_count - vm.purgeable_count + vm.wire_count + vm.compressor_page_count
        if pages < 0:
            return None
        return Sample(max(0, total - pages * page), vm.swapouts * page, level.value)

    return read


def sample(total):
    if sys.platform == "darwin":
        try:
            read = _darwin_reader()
            reading = read(total) if read else None
            if reading is not None:
                return reading
        except (AttributeError, OSError, ValueError):
            pass
    return _command_sample(total)


def _command_sample(total):
    out = ac._run(["/usr/bin/vm_stat"], timeout=1)
    pressure = ac._run(["/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level"], timeout=1).strip()
    page = re.search(r"page size of (\d+) bytes", out)
    counters = dict(re.findall(r"^([^:\n]+):\s*(\d+)\.?$", out, re.M))
    required = ("Anonymous pages", "Pages wired down", "Pages occupied by compressor", "Swapouts")
    if pressure not in {"1", "2", "4"} or not page or not all(k in counters for k in required):
        return None
    try:
        size = int(page[1])
        available = ac._vm_avail(out, total)
        if size in (4096, 16384) and 0 <= available <= total:
            return Sample(available, int(counters["Swapouts"]) * size, int(pressure))
    except (ValueError, IndexError):
        pass
    return None


class Policy:
    """Use available RAM directly. It already excludes the model's resident pages."""

    def __init__(self, floor, ceiling, reserve):
        self.floor, self.ceiling, self.reserve = floor, ceiling, reserve
        self.last = None
        self.tight = self.room = 0

    def observe(self, reading, budget, used):
        prev, self.last = self.last, reading
        if reading is None or (prev and reading.swapout < prev.swapout):
            self.tight = self.room = 0
            return budget
        delta = reading.swapout - prev.swapout if prev else 0
        low = reading.available < 500_000_000 or reading.pressure > 1 or delta >= 16_000_000
        # A large Mac may have started with little RAM. Grow only as demand fills
        # the previous increment, allowing space for future KV and other apps.
        spare = reading.available - max(0, budget - used) - self.reserve
        high = not low and delta == 0 and spare >= 750_000_000 and used >= budget * 0.90
        self.tight = self.tight + 1 if low else 0
        self.room = self.room + 1 if high else 0
        critical = reading.pressure == 4 or reading.available < 150_000_000 or delta >= 128_000_000
        if critical or self.tight >= 3:
            self.tight = self.room = 0
            step = max(250_000_000, budget // 8)
            return max(self.floor, budget - step * (2 if critical else 1))
        if self.room >= 6:
            self.room = 0
            step = min(500_000_000, max(125_000_000, budget // 16))
            return min(self.ceiling, budget + step)
        return budget


class Monitor:
    """One sampler per session. Only the engine owner changes a busy cache."""

    def __init__(self, engine, total, ceiling, reserve):
        self.engine = engine
        self.total = round(total * GB)
        self.policy = Policy(round(ac.MIN_RAM_TIER_GB * GB), round(ceiling * GB), round(reserve * GB))
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.idle = False
        self.pending = None
        self.limit = self.target = int(engine.budget)
        self.last_applied = None
        self.changes = 0
        self.state = "waiting for sample"
        self.thread = threading.Thread(target=self._watch, daemon=True, name="memory-sampler")
        self.thread.start()

    def close(self):
        self.stop.set()
        self.thread.join()

    def _watch(self):
        while not self.stop.wait(INTERVAL):
            try:
                reading = sample(self.total)
            except (OSError, ValueError, UnicodeError):
                reading = None
            with self.lock:
                if self.stop.is_set():
                    return
                self._record(time.monotonic(), reading)
                if self.idle:
                    self._apply(idle=True)

    def apply(self, *, idle=False):
        if self.pending:
            with self.lock:
                self._apply(idle=idle)

    def _record(self, when, reading):
        # Fold older samples into one decision while the owner is busy. Never
        # inspect the engine here: a prompt may temporarily lower its budget.
        if self.pending:
            self._observe(*self.pending, used=0)
        self.pending = when, reading

    def _observe(self, when, reading, used):
        if self.last_applied is not None and when - self.last_applied > INTERVAL * 2:
            self.policy.observe(None, 0, 0)
            self.target = self.limit
        self.last_applied = when
        decision = self.policy.observe(reading, self.limit, used)
        if self.target == self.limit or decision < self.target:
            self.target = decision

    def _apply(self, idle):
        if not self.pending:
            return
        when, reading = self.pending
        self.pending = None
        if time.monotonic() - when > INTERVAL * 2:
            self.policy.observe(None, 0, 0)
            self.target = self.limit
            self.state = "sample unavailable"
            return
        e = self.engine
        self._observe(when, reading, 0 if idle else e.cache_bytes)
        self.state = "monitoring" if reading else "sample unavailable"
        if self.target != self.limit:
            try:
                e.resize_expert_cache(self.target)
            except Exception:
                # A failed optional adjustment must not kill the idle sampler
                # or the HTTP event loop. Retry only on fresh pressure evidence.
                self.target = self.limit
                self.policy.observe(None, 0, 0)
                self.state = "resize failed"
                return
            self.limit = self.target
            self.changes += 1
            self.state = "resized"

    def summary(self):
        e = self.engine
        return (f"{e.cache_bytes / GB:.2f} GB cached · {e.budget / GB:.2f} GB limit · "
                f"{self.changes} changes · {self.state}")


@contextmanager
def waiting(session):
    """Lend the idle cache to the sampler only during a blocking chat read."""
    monitor = getattr(session, "live_memory", None)
    if not isinstance(monitor, Monitor) or getattr(session, "dirty", False):
        yield
        return
    monitor.engine._wait_tail()
    try:
        with monitor.lock:
            monitor.idle = True
        yield
    finally:
        with monitor.lock:
            monitor.idle = False
