import os
import unittest

from meteor_align.render_resources import process_memory


class ProcessMemoryTests(unittest.TestCase):
    @unittest.skipUnless(os.name == 'nt', 'Windows counters')
    def test_peaks_cover_a_live_allocation(self):
        block = bytearray(20_000_000)
        memory = process_memory()
        self.assertGreater(memory['peak_working_set_bytes'], len(block))
        self.assertGreater(memory['peak_commit_bytes'], len(block))


if __name__ == '__main__':
    unittest.main()
