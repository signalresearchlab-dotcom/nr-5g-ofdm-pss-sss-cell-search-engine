import unittest
from scripts.nr_5g_cell_search import run_5g_nr_cell_search

class TestNr5gCellSearch(unittest.TestCase):
    def test_pci_428_lock(self):
        rep = run_5g_nr_cell_search()
        self.assertEqual(rep["detected_pci"], 428)
        self.assertTrue(rep["pci_lock_verified"])
        self.assertLessEqual(rep["timing_error_samples"], 2)
        self.assertLessEqual(rep["cfo_error_hz"], 100.0)

if __name__ == "__main__":
    unittest.main()
