"""Protocol invariants for the optimization/validation split."""
import unittest
from unittest.mock import patch

from vehicle import reconnect_audit as audit
from vehicle.reconnect_experiment import DEV, grid, rank, select, variants


class ReconnectProtocolTests(unittest.TestCase):
    def candidates(self):
        return [dict(method=method, sequence="COMBINED_SEQ", frames=5027, split=DEV,
                     HOTA=70., IDF1=80., IDSW=50, CLR_FP=100)
                for method in ["baseline", *grid()]]

    def test_incomplete_development_or_validation_data_cannot_select_policy(self):
        rows = self.candidates()
        for wrong in [rows[:-1], rows + rows[:1],
                      [dict(r, split="val") for r in rows],
                      [dict(r, sequence="0003") for r in rows],
                      [dict(r, frames=2981) for r in rows]]:
            with self.assertRaises(ValueError):
                select(wrong)

    def test_joint_improvement_precedes_score_then_false_positives(self):
        rows = self.candidates()
        rows[1].update(HOTA=76., IDF1=81., IDSW=51)
        rows[2].update(HOTA=70., IDSW=49)
        rows[3].update(HOTA=70., IDSW=49, CLR_FP=90)
        self.assertGreater(rank(rows[2], rows[0]), rank(rows[1], rows[0]))
        choice = select(rows)
        self.assertEqual(choice["method"], rows[3]["method"])
        self.assertEqual(choice["split"], DEV)

    def test_all_factor_combinations_and_unchanged_control(self):
        for policy in grid().values():
            cases = variants(policy)
            factors = {(bool(p.low), bool(p.motion), bool(p.lifetime))
                       for p in cases.values() if p}
            self.assertEqual(len(factors), 7)
            self.assertIsNone(cases["baseline"])
            self.assertFalse(cases["state_only"].emit)
            self.assertEqual(cases["full"], policy)

    def test_switch_in_middle_is_not_counted_as_stable(self):
        old = {8: {1: 4, 4: 5}, 9: {1: 7, 2: 7}, 12: {3: 4, 5: 8}, 13: {8: 5, 9: 1}}
        new = {8: {1: 9, 2: 10, 4: 9}, 9: {1: 7, 2: 8}, 12: {3: 2, 5: 2}, 13: {8: 7}}
        with patch.object(audit, "associations", side_effect=[old, new]):
            rows = list(audit.anchor_rows(None, "0000"))
        self.assertEqual([row["status"] for row in rows],
                         ["still_switch", "new_switch", "stable", "missing_endpoint"])
        self.assertEqual(rows[0]["full_matched"], 3)
        self.assertEqual(rows[2]["missing_frames"], 1)
