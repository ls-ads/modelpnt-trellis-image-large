import unittest

import torch

from structure_compare import compare


class OccupancyTest(unittest.TestCase):
    def test_equal_counts_can_hide_changes(self):
        ref = torch.tensor([[True, True, False], [False, False, True]])
        test = torch.tensor([[False, True, True], [False, False, True]])
        scores = compare(ref, test)
        self.assertEqual(scores["sites"], [2,1])
        self.assertEqual(scores["changes"], [2,0])
        self.assertAlmostEqual(scores["iou"][0], 1/3)
        self.assertEqual(scores["iou"][1], 1)
        with self.assertRaises(ValueError):
            compare(ref, torch.zeros_like(test))
        with self.assertRaises(ValueError):
            compare(ref, test[:1])
