from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from policy.scripted import perception, skill_pocket


@pytest.mark.parametrize("fit_xy, kind, hole, use_fit", [
    ((0.659, -0.512), "nut_m36", 0.26, True),
    ((0.659, -0.512), "nut_m30", 0.26, False),
    ((0.689, -0.512), "nut_m36", 0.26, False),
    ((0.659, -0.512), "nut_m36", 0.0, False),
])
def test_partial_closeup_fit_needs_survey_agreement(monkeypatch, fit_xy, kind, hole, use_fit):
    policy = SimpleNamespace(episode="episode", _last_q=Mock(), _say=Mock(), queue=[])
    st = skill_pocket._state(policy)
    st.goal_seat = st.seat = "hex_m36"
    st.matching_size_select = None
    survey_xy = (0.650, -0.531)
    st.target = {"xy": survey_xy, "flat_yaw": -0.04, "survey": {"hole": hole}, "standing": False}
    fit = {"xy": fit_xy, "flat_yaw": 0.49, "kind": kind, "iou": 0.47}
    monkeypatch.setattr(perception, "view_settled", lambda *_: True)
    monkeypatch.setattr(perception, "_robot_mask", lambda: None)
    monkeypatch.setattr(skill_pocket, "_rgb", lambda _: None)
    monkeypatch.setattr(skill_pocket, "measure_nut", lambda *_: fit)
    monkeypatch.setattr(skill_pocket, "measure_standing", lambda *_: None)
    pick = Mock(return_value=([], None))
    monkeypatch.setattr(skill_pocket, "plan_pick", pick)

    skill_pocket._look_and_pick(policy, None, None)

    pick.assert_called_once()
    picked = pick.call_args.args[1]
    assert picked["xy"] == (fit_xy if use_fit else survey_xy)
    assert picked["flat_yaw"] == (fit["flat_yaw"] if use_fit else -0.04)


@pytest.mark.parametrize("seat, survey_xy, standing, knocks, fit, side, should_knock", [
    ("hex_m36", (0.537, 0.254), False, 0,
     {"xy": (0.565, 0.220), "kind": "nut_m30", "iou": 0.65},
     {"xy": (0.560, 0.219), "kind": "nut_m36", "dims": (0.032, 0.056)}, True),
    ("hex_m24", (0.618, -0.451), True, 1,
     {"xy": (0.634, -0.461), "kind": "nut_m24", "iou": 0.56},
     {"xy": (0.633, -0.460), "kind": "nut_m30", "dims": (0.028, 0.033)}, False),
    ("hex_m24", (0.546, -0.487), True, 1,
     {"xy": (0.547, -0.484), "kind": "nut_m24", "iou": 0.43},
     {"xy": (0.552, -0.482), "kind": "nut_m30", "dims": (0.026, 0.034)}, True),
])
def test_standing_nut_confirmation(monkeypatch, seat, survey_xy, standing, knocks, fit, side, should_knock):
    policy = SimpleNamespace(episode="episode", fixture=(), _last_q=Mock(), _say=Mock(), queue=[])
    st = skill_pocket._state(policy)
    st.goal_seat = st.seat = seat
    st.knocks = knocks
    st.target = {"xy": survey_xy, "standing": standing, "survey": {}}
    monkeypatch.setattr(perception, "view_settled", lambda *_: True)
    monkeypatch.setattr(perception, "_robot_mask", lambda: None)
    monkeypatch.setattr(skill_pocket, "_rgb", lambda _: None)
    monkeypatch.setattr(skill_pocket, "measure_nut", lambda *_: fit)
    monkeypatch.setattr(skill_pocket, "measure_standing", lambda *_: side)
    monkeypatch.setattr(skill_pocket, "tool_yaw", lambda _: 0.0)
    knock = Mock(return_value=([([0.0] * 6, 0.0)], (0.58, 0.18)))
    look = Mock(return_value=[([0.0] * 6, 1.0)])
    pick = Mock()
    monkeypatch.setattr(skill_pocket, "plan_knock", knock)
    monkeypatch.setattr(skill_pocket, "plan_look", look)
    monkeypatch.setattr(skill_pocket, "plan_pick", pick)

    skill_pocket._look_and_pick(policy, None, None)

    pick.assert_not_called()
    if should_knock:
        knock.assert_called_once_with(policy._last_q.return_value, side, policy.fixture)
        assert st.knocks == knocks + 1
    else:
        knock.assert_not_called()
        look.assert_called_once_with(policy._last_q.return_value, fit["xy"], skill_pocket.SIXTY)
        assert not st.target["standing"]


@pytest.mark.parametrize("kind, expected_z", [("nut_m30", 0.0646), ("nut_m24", 0.0635)])
def test_insert_releases_matching_m30_deeper(monkeypatch, kind, expected_z):
    joints = [0.0] * 6
    monkeypatch.setattr(skill_pocket, "tool_yaw", lambda _: 0.0)
    monkeypatch.setattr(skill_pocket.geom, "gripperframe", lambda _: np.eye(4))
    monkeypatch.setattr(skill_pocket, "seat_pose", lambda *_: (0.6, -0.1, 0.0, -0.072, -0.085))
    move = Mock(return_value=[joints])
    descend = Mock(return_value=[joints])
    monkeypatch.setattr(skill_pocket.motion, "move_to", move)
    monkeypatch.setattr(skill_pocket.motion, "cart_path", descend)

    assert skill_pocket.plan_insert(joints, None, kind, "hex_m30") is not None

    release_target = descend.call_args_list[2].args[1]
    assert release_target == pytest.approx([0.6, -0.1, expected_z])


@pytest.mark.parametrize("kind, shift, refined, expected, refines", [
    ("nut_m30", .003, (0.602, -0.1, 0.01), (0.602, -0.1), True),
    ("nut_m30", .003, None, (0.603, -0.1), True),
    ("nut_m30", .003, (0.61, -0.1, 0.01), (0.603, -0.1), True),
    ("nut_m30", .001, (0.601, -0.1, 0.01), None, False),
    ("nut_m24", .003, (0.602, -0.1, 0.01), (0.603, -0.1), False),
])
def test_matching_m30_uses_supported_refined_pocket(monkeypatch, kind, shift, refined, expected, refines):
    policy = SimpleNamespace(episode="episode", fixture=(0.6, -0.1, 0.0), _say=Mock())
    st = skill_pocket._state(policy)
    st.seat = "hex_m30"
    st.target = {"kind": kind}
    monkeypatch.setattr(perception, "view_settled", lambda *_: True)
    monkeypatch.setattr(skill_pocket, "_rgb", lambda _: None)
    monkeypatch.setattr(skill_pocket, "seat_pose", lambda *_: (0.6, -0.1, 0.0, -0.072, -0.085))
    monkeypatch.setattr(skill_pocket, "measure_pocket",
                        lambda *_: {"xy": (0.6 + shift, -0.1), "score": 1.0, "shift": shift})
    refine = Mock(return_value=refined)
    insert = Mock()
    monkeypatch.setattr(skill_pocket, "refine_seat", refine)
    monkeypatch.setattr(skill_pocket, "_insert", insert)

    skill_pocket._look_pocket_and_insert(policy, None, None)

    assert refine.called == refines
    insert.assert_called_once_with(policy, st, expected)
