"""Fallback instruction parsing and decoy-safe target choice: PYTHONPATH=.:rc_sdk python -m unittest scripts.test_fallback"""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from policy.scripted import fallback as fb
from policy.scripted import planner

BOLT = lambda xy, length: {"xy": xy, "length": length, "width": 0.02, "hole": 0.0}
NUT = lambda xy, length: {"xy": xy, "length": length, "width": length * 0.87, "hole": 0.2}


class Parse(unittest.TestCase):
    def test_public_fixture_phrasings(self):
        jobs = fb.parse("Insert the bolt nearer the tray into the hole that matches its size, then seat the nut in the hex pocket that matches its size.")
        self.assertEqual([(j["kind"], j["qual"], j["dest"]) for j in jobs], [("bolt", "near:tray", "hole"), ("nut", None, "pocket")])
        jobs = fb.parse("Seat the nut in its hex pocket and the smaller bolt in its hole.")
        self.assertEqual([(j["kind"], j["qual"], j["dest"]) for j in jobs], [("nut", None, "pocket"), ("bolt", "small", "hole")])

    def test_size_synonyms_and_exclusions(self):
        self.assertEqual(fb.parse("Set the M24 nut into the hexagonal recess that fits it."),
                         [{"kind": "nut", "size": 24, "qual": None, "dest": "pocket"}])
        self.assertEqual([j["kind"] for j in fb.parse("Put the washer in the tray, not the nut.")], ["washer"])
        self.assertEqual([j["dest"] for j in fb.parse("Put the bolt and the washer in the tray.")], ["tray", "tray"])


class Pick(unittest.TestCase):
    anchors = {"tray": (0.55, 0.09), "fixture": (0.55, 0.0)}

    def test_never_guesses_between_same_kind(self):
        dets = [BOLT([0.7, -0.15], 0.060), BOLT([0.7, -0.34], 0.085)]
        self.assertIsNone(fb.pick(dets, {"kind": "bolt", "size": None, "qual": None, "dest": "hole"}, self.anchors))
        self.assertIs(fb.pick(dets, {"kind": "bolt", "size": None, "qual": "small", "dest": "hole"}, self.anchors), dets[0])
        self.assertIs(fb.pick(dets, {"kind": "bolt", "size": None, "qual": "large", "dest": "hole"}, self.anchors), dets[1])
        self.assertIs(fb.pick(dets, {"kind": "bolt", "size": 24, "qual": None, "dest": "hole"}, self.anchors), dets[1])

    def test_qualifier_needs_both_parts_in_view(self):
        dets = [BOLT([0.7, -0.15], 0.085)]
        self.assertIsNone(fb.pick(dets, {"kind": "bolt", "size": None, "qual": "small", "dest": "hole"}, self.anchors))
        dets = [BOLT([0.7, -0.15], 0.084), BOLT([0.7, -0.34], 0.085)]   # sizes too close to tell apart
        self.assertIsNone(fb.pick(dets, {"kind": "bolt", "size": None, "qual": "large", "dest": "hole"}, self.anchors))

    def test_seat_matches_size(self):
        self.assertEqual(fb.seat_for({"kind": "bolt", "size": None, "qual": None, "dest": "hole"}, BOLT([0, 0], 0.086)), "bore_m24")
        self.assertEqual(fb.seat_for({"kind": "nut", "size": None, "qual": None, "dest": "pocket"}, NUT([0, 0], 0.052)), "hex_m30")
        self.assertEqual(fb.seat_for({"kind": "nut", "size": 24, "qual": None, "dest": None}, NUT([0, 0], 0.052)), "hex_m24")
        self.assertEqual(fb.seat_for({"kind": "washer", "size": None, "qual": None, "dest": "tray"}, NUT([0, 0], 0.06)), "tray")
        self.assertEqual(fb.seat_for({"kind": "nut", "size": None, "qual": None, "dest": "pocket"}, NUT([0, 0], 0.034)), "hex_m24")


class Engage(unittest.TestCase):
    def test_fixture_carry_needs_image_evidence_only_after_a_release(self):
        det = BOLT([0.8, -0.3], 0.085)
        obs = {"instruction": "Put the M24 bolt in its hole.", "images": {"wrist": "image"}}
        marked = SimpleNamespace(part_change=lambda _: planner.MOVED, filled=lambda seats: seats)
        stationary = SimpleNamespace(part_change=lambda _: 0.0, filled=lambda seats: seats)
        empty_seat = SimpleNamespace(part_change=lambda _: planner.MOVED, filled=lambda _: [])
        cases = (
            (0, [], False, None, True),
            (1, [], False, None, False),
            (0, [{"seat": "hex_m30"}], False, None, False),
            (0, [], True, None, False),
            (1, [], False, marked, True),
            (1, [], False, stationary, False),
            (1, [], False, empty_seat, False),
        )
        for planned in (False, True):
            for placed, done, released, evidence, expected in cases:
                with self.subTest(planned=planned, placed=placed, done=done, released=released, evidence=evidence):
                    policy = SimpleNamespace(
                        fixture=(0.5, 0.0, 0.0), placed=placed, done_goals=done, evidence=evidence,
                        fb={"jobs": fb.parse(obs["instruction"]), "tries": 0, "released": released},
                        _plan_pick=Mock(return_value=True), _say=Mock(),
                    )
                    goal = {"seat": "bore_m24", "part": det, "kind": "bolt"} if planned else None
                    with patch("policy.scripted.policy._rgb"), patch.object(fb.perception, "detect_parts", return_value=[det]):
                        fb.engage(policy, obs, None, goal)
                    self.assertEqual(policy._plan_pick.called, expected)
                    self.assertEqual(policy.phase, "fb_check" if expected else "done")


if __name__ == "__main__":
    unittest.main()
