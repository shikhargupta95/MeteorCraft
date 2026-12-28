"""The flight recorder writes each event straight to disk and ties it to the action and thread."""
import tempfile
import threading
import unittest
from pathlib import Path

from meteorcraft_ui import trace


class TraceTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.addCleanup(trace.stop)
        trace.start(self.dir.name)

    def lines(self):
        return (Path(self.dir.name) / "trace.log").read_text(encoding="utf-8").splitlines()

    def test_scope_records_begin_end_parent_and_restores_id(self):
        with trace.scope("outer") as outer:
            with trace.scope("inner", n=3) as inner:
                trace.event("work", key="v")
                self.assertEqual(trace.current(), inner)
            self.assertEqual(trace.current(), outer)
        self.assertEqual(trace.current(), "")
        text = "\n".join(self.lines())
        self.assertIn("begin inner parent=%s n=3" % outer, text)
        self.assertIn("%s work key=v" % inner, text)
        self.assertIn("end outer failed=False", text)

    def test_failed_scope_is_marked_and_reraises(self):
        with self.assertRaises(ValueError):
            with trace.scope("boom"):
                raise ValueError
        self.assertIn("end boom failed=True", "\n".join(self.lines()))

    def test_thread_name_and_adopted_id(self):
        with trace.scope("job") as job:
            def run():
                trace.adopt(job)
                trace.event("in-worker")
            thread = threading.Thread(target=run, name="worker-1")
            thread.start()
            thread.join()
        self.assertTrue(any(" worker-1 %s in-worker" % job in line for line in self.lines()))

    def test_traced_decorator(self):
        @trace.traced
        def slot():
            return 5
        self.assertEqual(slot(), 5)
        self.assertIn("begin TraceTest.test_traced_decorator.<locals>.slot", "\n".join(self.lines()))

    def test_previous_run_is_kept_and_tailed(self):
        trace.event("last-before-crash")
        trace.start(self.dir.name)
        self.assertIn("last-before-crash", trace.previous_tail(self.dir.name, 5))

    def test_rotates_past_the_limit(self):
        old, trace.LIMIT = trace.LIMIT, 400
        self.addCleanup(setattr, trace, "LIMIT", old)
        for number in range(40):
            trace.event("fill", number=number)
        self.assertTrue((Path(self.dir.name) / "trace.prev.log").is_file())
        self.assertLess(len(self.lines()), 40)

    def test_a_polled_line_is_counted_not_repeated(self):
        for _ in range(5):
            trace.event("poll", state="idle")
        trace.event("other")
        text = "\n".join(self.lines())
        self.assertEqual(text.count("poll state=idle"), 1)
        self.assertIn("previous line repeated 4 more times", text)

    def test_without_start_nothing_breaks(self):
        trace.stop()
        trace.event("ignored")
        with trace.scope("also-ignored"):
            pass


if __name__ == "__main__":
    unittest.main()
