from unittest.mock import Mock, patch

from policy.scripted.skill_hole import HoleRun


def test_close_up_can_only_refine_to_an_unoccupied_larger_bore():
    policy = Mock()
    policy.done_goals = [{"seat": "bore_m30"}]
    bolt = {"length": 0.12, "width": 0.045, "hole": 0.0}
    run = HoleRun(policy, {"part": bolt, "seat": "bore_m24", "refine_bore": True})

    run._refine_bore(bolt)
    assert run.bore == "bore_m24"
    policy.done_goals.clear()
    run._refine_bore(bolt)
    assert run.bore == "bore_m30"
    assert run.refined_bore == "bore_m30"


def test_refined_bore_rejects_raw_grip_outside_head_band():
    bolt = {"length": 0.12, "width": 0.045, "hole": 0.0}
    policy = Mock(done_goals=[])
    run = HoleRun(policy, {"part": bolt, "seat": "bore_m24", "refine_bore": True})
    run._refine_bore(bolt)
    run.info = {"bore": "bore_m30", "probes": 0}
    with patch.object(run, "_release_and_survey") as release:
        run._check(None, None, 0.44)
    release.assert_called_once_with("grip does not confirm the close-up size")


def test_laydown_reacquisition_ignores_stationary_parts_and_requires_unique_fragment():
    policy = Mock(fixture=(0.55, 0, 0))
    moved = {"xy": (0.58, -0.30), "length": 0.030, "width": 0.016, "hole": 0.0}
    decoy = {"xy": (0.65, -0.32), "length": 0.065, "width": 0.026, "hole": 0.0}
    run = HoleRun(policy, {"part": moved, "seat": "bore_m16", "reacquire": True, "stationary": [decoy["xy"]]})
    run.lay_xy = moved["xy"]

    assert run._lay_candidates([decoy, moved], 0.12) == [moved]
    assert run._lay_candidates([decoy], 0.12) == []
    assert run._lay_candidates([moved, {**moved, "xy": (0.56, -0.29)}], 0.12) == []


def test_moved_bolt_filter_rejects_oversize_but_keeps_fragments():
    fragment = {"xy": (0.62, -0.30), "length": 0.023}
    full = {**fragment, "length": 0.070}
    decoy = {**fragment, "length": 0.093}
    goal = {"part": fragment, "seat": "bore_m16"}
    run = HoleRun(Mock(), goal)

    assert run._moved_bolt_detections([fragment, full, decoy]) == [fragment, full]
    assert run._moved_bolt_detections([decoy]) == []
    assert HoleRun(Mock(), goal, trust_seat=False)._moved_bolt_detections([decoy]) == [decoy]
    assert HoleRun(Mock(), {**goal, "refine_bore": True})._moved_bolt_detections([decoy]) == [decoy]
