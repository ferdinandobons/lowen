"""Simulate a pool that enqueues a read and raises before exposing its Future."""
import gc
import threading
import unittest
import weakref

from pockettitan.core.blobio import BlobFile


class Owner:
    pass


class LostFuture(unittest.TestCase):
    def test_pool_keeps_owner(self):
        for urgent in (False, True):
            pending = []

            class Pool:
                def submit(self, *work):
                    pending.append(work)
                    raise RuntimeError("thread unavailable")

            file = BlobFile.__new__(BlobFile)
            file.sched = 0
            file.pool = file.urgent = Pool()
            owner = Owner()
            ref = weakref.ref(owner)
            file._read = lambda addr, size, off: ref() is not None
            with self.assertRaisesRegex(RuntimeError, "thread unavailable"):
                file.submit(1, 2, 3, urgent=urgent, owner=owner)
            del owner
            gc.collect()
            fn, *args = pending.pop()
            self.assertTrue(fn(*args))
            del fn, args
            gc.collect()
            self.assertIsNone(ref())

    def test_priority_queue_owns_buffer_before_return(self):
        file = BlobFile.__new__(BlobFile)
        file.sched, file.cv, file.seq, file.stop = 1, threading.Condition(), 0, False
        file.pq = []
        owner = Owner()
        ref = weakref.ref(owner)
        file._read = lambda addr, size, off: None
        file.submit(1, 2, 3, owner=owner)
        del owner
        gc.collect()
        self.assertIsNotNone(ref())
        file.pq.clear()
        gc.collect()
        self.assertIsNone(ref())

    def test_idle_worker_releases_owner(self):
        file = BlobFile.__new__(BlobFile)
        file.sched, file.cv, file.seq, file.stop = 1, threading.Condition(), 0, False
        file.pq = []
        file._read = lambda addr, size, off: None
        released = threading.Event()
        owner = Owner()
        ref = weakref.ref(owner, lambda _: released.set())
        worker = threading.Thread(target=file._serve)
        worker.start()
        try:
            future = file.submit(1, 2, 3, owner=owner)
            future.result(timeout=2)
            del owner, future
            self.assertTrue(released.wait(2))
            self.assertIsNone(ref())
        finally:
            with file.cv:
                file.stop = True
                file.cv.notify()
            worker.join(timeout=2)
