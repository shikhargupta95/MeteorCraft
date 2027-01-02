"""Concurrent publication of JSON documents, and the bounded replace retry."""
import json
import os
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from meteor_align.project import save_project


class AtomicCache(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="atomic-")
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.target = self.out / "slot.json"

    def test_concurrent_writers_publish_complete_documents_without_leftovers(self):
        def write(k):
            for n in range(8):
                save_project(self.target, dict(writer=k, number=n, payload=str(k) * 5000))
                for attempt in range(10):
                    try:
                        record = json.loads(self.target.read_text(encoding="utf-8"))
                        break
                    except PermissionError:
                        if attempt == 9:
                            raise
                        time.sleep(.01)
                self.assertEqual(record["payload"], str(record["writer"]) * 5000)

        with ThreadPoolExecutor(max_workers=8) as workers:
            list(workers.map(write, range(8)))
        self.assertEqual(list(self.out.iterdir()), [self.target])

    def test_briefly_locked_destination_is_replaced_on_a_later_attempt(self):
        save_project(self.target, {"value": 1})
        replace, calls = os.replace, []

        def locked_twice(source, destination):
            calls.append(source)
            if len(calls) <= 2:
                raise PermissionError("locked")
            replace(source, destination)

        with patch("meteor_align.project.os.replace", locked_twice), patch("meteor_align.project.time.sleep"):
            save_project(self.target, {"value": 2})
        self.assertEqual(len(calls), 3)
        self.assertEqual(json.loads(self.target.read_text(encoding="utf-8")), {"value": 2})
        self.assertEqual(list(self.out.iterdir()), [self.target])

    def test_permanently_locked_destination_raises_and_keeps_the_old_document(self):
        save_project(self.target, {"value": 1})
        with patch("meteor_align.project.os.replace", side_effect=PermissionError("locked")) as replace, \
                patch("meteor_align.project.time.sleep") as sleep:
            with self.assertRaises(PermissionError):
                save_project(self.target, {"value": 2})
        self.assertEqual(replace.call_count, 8)
        self.assertAlmostEqual(sum(call.args[0] for call in sleep.call_args_list), 2.54)
        self.assertEqual(json.loads(self.target.read_text(encoding="utf-8")), {"value": 1})
        self.assertEqual(list(self.out.iterdir()), [self.target])


if __name__ == "__main__":
    unittest.main()
