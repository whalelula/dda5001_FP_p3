"""Run the project analysis exercises on small examples without a GPU."""

import unittest

from exercises import coverage_transitions, group_signal


class AnalysisExercises(unittest.TestCase):
    def test_group_counts_by_step(self):
        groups = {(7, "aa"): [1, 0, 0, 1], (7, "bb"): [0, 0, 0, 0],
                  (7, "cc"): [1, 1, 1, 1], (8, "aa"): [0, 0, 0, 0]}
        self.assertEqual(group_signal(groups), {
            7: {"all_correct": 1, "all_wrong": 1, "mixed": 1},
            8: {"all_correct": 0, "all_wrong": 1, "mixed": 0},
        })

    def test_coverage_uses_matching_ids_and_sorted_lists(self):
        base = {"gain-z": 0, "retain": 1, "lose": 4, "gain-a": 0, "neither": 0}
        grpo = {"gain-a": 2, "retain": 5, "neither": 0, "gain-z": 1, "lose": 0}
        self.assertEqual(coverage_transitions(base, grpo), {
            "retained": 1, "gained": 2, "lost": 1, "neither": 1,
            "gained_ids": ["gain-a", "gain-z"], "lost_ids": ["lose"],
        })


if __name__ == "__main__":
    unittest.main()
