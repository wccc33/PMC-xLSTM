# -*- coding: utf-8 -*-
"""Unit tests for the chronological 70/10/20 case-level split."""
import unittest


def _make_rows(n_cases=10):
    rows = []
    state = [0, 1, 3]
    for c in range(n_cases):
        # timestamps ordered by case index
        day = c + 1
        for e in range(3):
            rows.append([
                f"case{c}",
                f"2024/01/{day:02d} {e:02d}:00:00",
                f"2024/01/{day:02d} {e:02d}:30:00",
                c, 10 + c, 0.5,
            ])
    return rows, state


class SplitTest(unittest.TestCase):
    def setUp(self):
        # import in test so the test fails clearly if dependencies are missing
        from pmc.split import split_cases_chronological
        self.split = split_cases_chronological

    def test_counts_and_case_integrity(self):
        rows, state = _make_rows(10)
        train, val, test, all_tr = self.split(rows, state)
        self.assertEqual((len(train), len(val), len(test)), (7, 1, 2))
        self.assertEqual(len(train) + len(val) + len(test), len(all_tr))
        # every trace belongs to exactly one split and rows lost the 3 id/time columns
        seen = set()
        for split_name, traces in [("train", train), ("val", val), ("test", test)]:
            for tr in traces:
                cid = tr[0][0]  # first remaining column is case value after stripping? use id
                seen.add(id(tr))
                self.assertEqual(len(tr[0]), 3)  # 6 original columns - 3
        self.assertEqual(len(seen), 10)

    def test_boundary_rounding(self):
        # n=225 must give 157/23/45 (not 157/22/46 caused by 0.7+0.1 float truncation)
        rows, state = _make_rows(225)
        train, val, test, _ = self.split(rows, state)
        self.assertEqual((len(train), len(val), len(test)), (157, 23, 45))


if __name__ == "__main__":
    unittest.main()
