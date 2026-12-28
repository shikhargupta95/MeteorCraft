"""Background jobs leave start/run/done lines and carry the starting action's id, without behaving differently."""
import gc
import os
import sys
import tempfile
import unittest
import weakref
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtCore import QEventLoop, QObject, QRunnable, QThread, QThreadPool, QTimer
from PyQt5.QtWidgets import QApplication

from meteorcraft_ui import trace, trace_qt

APP = QApplication.instance() or QApplication([])  # kept alive: collecting it fast-fails Qt5Core


class Worker(QThread):
    def __init__(self, error=None, parent=None):
        super().__init__(parent)
        self.error = error
        self.seen = []

    def run(self):
        self.seen.append(trace.current())
        if self.error:
            raise self.error


class SuperWorker(Worker):
    def run(self):
        super().run()


class Job(QRunnable):
    def __init__(self, seen):
        super().__init__()
        self.seen = seen

    def run(self):
        self.seen.append(trace.current())


class TraceQtTest(unittest.TestCase):
    def setUp(self):
        trace_qt.install()
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.addCleanup(trace.stop)
        trace.start(self.dir.name)
        self.errors = []
        self.addCleanup(setattr, sys, "excepthook", sys.excepthook)
        sys.excepthook = lambda kind, value, tb: self.errors.append(value)

    def lines(self, name):
        text = (Path(self.dir.name) / "trace.log").read_text(encoding="utf-8")
        return [line.split(" ", 5) for line in text.splitlines() if line.split(" ")[4] == name]

    def finish(self, thread):
        loop = QEventLoop()
        thread.finished.connect(loop.quit)
        QTimer.singleShot(5000, loop.quit)
        thread.start()
        loop.exec_()
        self.assertTrue(thread.wait(5000))
        APP.processEvents()

    def test_install_twice_wraps_once(self):
        patched = QThread.start, QThreadPool.start
        trace_qt.install()
        self.assertEqual((QThread.start, QThreadPool.start), patched)

    def test_overridden_run_executes_once_with_the_starters_id(self):
        owner = QObject()
        worker = Worker(parent=owner)
        with trace.scope("action") as action:
            self.finish(worker)
        self.assertEqual(worker.seen, [action])
        for name in ("thread.start", "thread.run", "thread.done", "thread.finished"):
            self.assertEqual(len(self.lines(name)), 1, name)
        start, run = self.lines("thread.start")[0], self.lines("thread.run")[0]
        self.assertEqual((start[3], run[3]), (action, action))
        self.assertNotEqual(start[2], run[2])  # recorded from the worker thread
        finished = self.lines("thread.finished")[0]
        self.assertEqual(finished[2], start[2])  # delivered on the starting (GUI) thread
        self.assertIn("kind=Worker", run[5])
        self.assertIn("owner=QObject", run[5])
        self.assertIn("failed=False", self.lines("thread.done")[0][5])

    def test_restart_and_super_run_record_once_per_run(self):
        worker = SuperWorker()
        ids = []
        for _ in range(2):
            with trace.scope("again") as action:
                self.finish(worker)
            ids.append(action)
        self.assertEqual(worker.seen, ids)
        self.assertEqual(len(self.lines("thread.run")), 2)
        self.assertEqual(len(self.lines("thread.finished")), 2)

    def test_exception_still_propagates(self):
        error = ValueError("boom")
        self.finish(Worker(error))
        self.assertEqual(self.errors, [error])
        self.assertIn("failed=True", self.lines("thread.done")[0][5])

    def test_plain_qthread_still_runs_its_event_loop(self):
        thread = QThread()
        thread.started.connect(thread.quit)
        self.finish(thread)
        self.assertEqual(len(self.lines("thread.done")), 1)
        self.assertEqual(self.errors, [])

    def test_no_reference_cycle_delays_destruction(self):
        worker = Worker()
        self.finish(worker)
        gc.disable()
        self.addCleanup(gc.enable)
        ref = weakref.ref(worker)
        del worker
        self.assertIsNone(ref())

    def test_pool_job_adopts_id_and_keeps_auto_delete(self):
        for pool in (QThreadPool(), QThreadPool.globalInstance()):
            seen = []
            kept = Job(seen)
            kept.setAutoDelete(False)
            with trace.scope("submit") as action:
                pool.start(kept)
                pool.start(Job(seen), 1)  # temporary, owned by the pool
            self.assertTrue(pool.waitForDone(5000))
            self.assertEqual(seen, [action, action])
            self.assertFalse(kept.autoDelete())
            temporary = Job(seen)
            ref = weakref.ref(temporary)
            pool.start(temporary)
            del temporary
            self.assertTrue(pool.waitForDone(5000))
            gc.collect()
            self.assertIsNone(ref())  # autoDelete still releases the job
            seen.pop()
        self.assertEqual(len(self.lines("pool.submit")), 6)
        self.assertEqual(len(self.lines("pool.done")), 6)
        self.assertIn("kind=Job", self.lines("pool.run")[0][5])
        self.assertEqual(self.errors, [])


if __name__ == "__main__":
    unittest.main()
