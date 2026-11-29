from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from policy.scripted import skill_washer as washer


def test_measure_ring_ignores_nearer_wrong_size_and_solid_parts(monkeypatch):
    mask = np.zeros((360, 640), np.uint8)
    for u, outer, inner in ((295, 16, 0), (332, 12, 6), (368, 18, 10)):
        cv2.circle(mask, (u, 180), outer, 1, -1)
        if inner:
            cv2.circle(mask, (u, 180), inner, 0, -1)
    camera = np.eye(4)
    camera[2, 3] = washer.TABLE_Z + 1
    monkeypatch.setattr(washer.geom, "wrist_camera", lambda _: camera)
    monkeypatch.setattr(washer.geom, "focal", lambda _: 1000)
    monkeypatch.setattr(washer, "part_mask", lambda *_: mask)

    result = washer.measure_ring(None, None, (.012, 0), {20})

    assert result["size"] == 20
    assert result["xy"] == pytest.approx((.0484, -.0005), abs=.001)
    assert washer.measure_ring(None, None, (.012, 0), {33}) is None


def test_restack_rejects_undersized_ring_and_thin_blob():
    bolt = {"xy": (.70, -.5), "length": .067, "width": .015, "hole": 0}
    cut = {"xy": (.82, -.01), "length": .029, "width": .005, "hole": 0, "cut": True}
    small = {"xy": (.52, -.45), "length": .024, "width": .022, "hole": .29}
    ring = {"xy": (.40, -.36), "length": .036, "width": .036, "hole": .22}
    goals = [{"kind": "washer", "part": small}, {"kind": "bolt", "part": cut}]
    text = "Slide the washer over the standing bolt."

    assert not washer.restack(text, goals, [bolt, small, cut])
    goal, = washer.restack(text, goals, [bolt, small, cut, ring])
    assert goal["on"] is bolt
    assert goal["part"] is ring


@pytest.mark.parametrize("with_alternate", [False, True])
def test_restack_keeps_planner_standing_bolt(with_alternate):
    base = {"xy": (.7, -.5), "length": .044, "width": .042, "hole": 0}
    ring = {"xy": (.4, -.36), "length": .036, "width": .036, "hole": .22}
    alternate = {"xy": (.82, -.01), "length": .067, "width": .015, "hole": 0}
    alts = [alternate] if with_alternate else []
    planned = {"kind": "washer", "seat": None, "part": ring, "on": base, "base": base}

    goal, = washer.restack("Slide the washer over the standing bolt.", [planned], [base, ring, *alts])

    assert goal["on"] is base
    assert goal["part"] is ring
    assert goal["alts"] == alts


def test_restack_prefers_spawn_region_for_standing_bolt():
    bolt = {"xy": (.70, -.50), "length": .044, "width": .042, "hole": 0}
    blob = {"xy": (.10, -.21), "length": .067, "width": .015, "hole": 0}
    ring = {"xy": (.40, -.36), "length": .036, "width": .036, "hole": .22}
    planned = {"kind": "washer", "seat": None, "part": ring, "on": blob}

    goal, = washer.restack("Slide the washer over the standing bolt.", [planned], [bolt, blob, ring])

    assert goal["on"] is bolt


def test_standing_bolt_alternates_prefer_elongated_detection():
    bolt = {"xy": (.72, -.53), "length": .041, "width": .014, "hole": 0}
    nut = {"xy": (.51, -.45), "length": .024, "width": .020, "hole": 0}
    ring = {"xy": (.44, -.31), "length": .036, "width": .036, "hole": .22}

    assert washer._standing_candidates({"part": ring, "alts": [nut, bolt]}) == [bolt, nut]


def test_restack_recovers_bolt_fragment_from_merged_washer_detection():
    bolt = {"xy": (.675, -.524), "length": .037, "width": .013, "hole": 0}
    nut = {"xy": (.377, -.529), "length": .025, "width": .022, "hole": 0}
    joined = {**bolt, "xy": (.667, -.540), "length": .054, "merged": True}
    planned = {"kind": "washer", "seat": None, "part": joined, "on": nut, "base": nut}

    goal, = washer.restack("Put the washer on the bolt.", [planned], [bolt, nut])

    assert goal["on"] is bolt
    assert goal["part"] is joined
    assert planned["on"] is nut


@pytest.mark.parametrize("on, correction, expected", [
    ("washer", .006, [.506, 0]),
    ("washer", .001, None),
    (None, .006, None),
])
def test_registered_bolt_skill_uses_washer_seat_refinement(monkeypatch, on, correction, expected):
    seat = "bore_m30"
    policy = SimpleNamespace(episode="episode", fixture=(.5, 0, 0))
    washer._state(policy).seat_xy[seat] = [.5 + correction, 0]
    monkeypatch.setattr(washer, "seat_pose", lambda *_: (.5, 0, 0, 0, 0))
    wrapped = washer.register({seat: lambda p, goal, obs, joints: goal})[seat]
    goal = {"kind": "bolt", "seat": seat, "on": on}

    assert wrapped(policy, goal, None, None).get("washer_bore_xy") == expected
    assert "washer_bore_xy" not in goal


@pytest.mark.parametrize("grip", [0.073, 0.172])
def test_release_does_not_descend_if_grip_is_lost_during_carry(monkeypatch, grip):
    survey = []
    policy = SimpleNamespace(episode="episode", _say=lambda _: None, queue=[])
    st = washer._state(policy)
    st.release = [(np.zeros(6), 1.0)]
    st.carry_grip = 0.27
    monkeypatch.setattr(washer, "_to_survey", lambda p, phase: survey.append((p, phase)))

    washer._release(policy, {"proprio": {"gripper": grip}}, None)

    assert not policy.queue
    assert survey == [(policy, "survey")]


@pytest.mark.parametrize("size, on_bolt, straight", [(20, True, True), (20, False, False), (33, True, False)])
def test_small_washer_carries_straight_over_a_bolt(monkeypatch, size, on_bolt, straight):
    q = np.zeros(6)
    steps = []
    monkeypatch.setattr(washer, "SMALL_WASHER_BOLT_CART", True)   # the opt-in cartesian carry (RC_WASHER_BOLT_CART=1)
    monkeypatch.setattr(washer, "tool_yaw", lambda _: 0)
    monkeypatch.setattr(washer, "inside", lambda _: True)
    monkeypatch.setattr(washer.geom, "gripperframe", lambda _: np.eye(4))
    monkeypatch.setattr(washer.motion, "move_to", lambda *_: [q])

    def cart_path(*_, step=None):
        steps.append(step)
        return [q]

    monkeypatch.setattr(washer.motion, "cart_path", cart_path)

    assert washer.plan_place(q, (.5, -.1), -.1, size, on_bolt=on_bolt)
    assert (washer.SMALL_WASHER_BOLT_CARRY_STEP in steps) is straight


def test_small_washer_onto_a_bolt_uses_the_joint_carry_by_default(monkeypatch):
    q = np.zeros(6)
    steps = []
    monkeypatch.setattr(washer, "SMALL_WASHER_BOLT_CART", False)
    monkeypatch.setattr(washer, "tool_yaw", lambda _: 0)
    monkeypatch.setattr(washer, "inside", lambda _: True)
    monkeypatch.setattr(washer.geom, "gripperframe", lambda _: np.eye(4))
    monkeypatch.setattr(washer.motion, "move_to", lambda *_: [q])
    monkeypatch.setattr(washer.motion, "cart_path", lambda *_, step=None: steps.append(step) or [q])
    assert washer.plan_place(q, (.5, -.1), -.1, 20, on_bolt=True)
    assert washer.SMALL_WASHER_BOLT_CARRY_STEP not in steps
