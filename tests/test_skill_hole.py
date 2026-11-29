from unittest.mock import Mock, patch

from policy.scripted import skill_hole_i14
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


def test_laydown_reacquisition_scales_bounds_to_bore_size():
    policy = Mock(fixture=(0.55, 0, 0))
    m24 = {"xy": (0.55, -0.30), "length": 0.088, "width": 0.038, "hole": 0.0}
    run_m24 = HoleRun(policy, {"part": m24, "seat": "bore_m24", "reacquire": True})
    run_m24.lay_xy = (0.53, -0.34)
    assert run_m24._lay_candidates([m24], 0.10) == [m24]

    run_m16 = HoleRun(policy, {"part": m24, "seat": "bore_m16", "reacquire": True})
    run_m16.lay_xy = (0.53, -0.34)
    assert run_m16._lay_candidates([m24], 0.10) == []


def test_inward_probe_on_empty_initial_grasp_and_centering_on_head():
    import numpy as np

    policy = Mock(done_goals=[])
    policy._last_q.return_value = np.zeros(6)
    policy.queue = []
    bolt = {"xy": (0.66, -0.30), "length": 0.082, "width": 0.036, "hole": 0.0, "head_yaw": -1.2}
    run = HoleRun(policy, {"part": bolt, "seat": "bore_m24"})
    run.info = {"bore": "bore_m24", "probes": 0, "xy": (0.67, -0.32), "z": -0.04, "R": np.eye(3), "head_yaw": -1.2}

    fake_path = [(np.zeros(6), 0.0)]
    with patch("policy.scripted.skill_hole.plan_probe", return_value=fake_path) as probe_fn:
        run._check(None, None, 0.073)
    probe_fn.assert_called_once()
    assert probe_fn.call_args.kwargs["step"] < 0
    assert probe_fn.call_args.kwargs["count_probe"] is False

    run.info["inward"] = 1
    with patch("policy.scripted.skill_hole.plan_probe", return_value=fake_path) as center_fn:
        run._check(None, None, 0.327)
    center_fn.assert_called_once()
    assert center_fn.call_args.kwargs["step"] < 0
    assert center_fn.call_args.kwargs["count_probe"] is False
    assert run.info["centered"] is True


def test_closeup_soft_contrast_recovers_truncated_bolt():
    import numpy as np

    policy = Mock(done_goals=[], fixture=(0.55, 0, 0))
    t0 = {"xy": (0.45, -0.50), "length": 0.050, "width": 0.025, "hole": 0.0, "axis_yaw": -2.4, "head_yaw": 0.7}
    full = {"xy": (0.508, -0.504), "length": 0.122, "width": 0.052, "hole": 0.0, "cut": False,
            "axis_yaw": 2.6, "head_yaw": 2.6, "pixels": 1179}
    run = HoleRun(policy, {"part": t0, "seat": "bore_m30"})
    run.look_q = np.zeros(6)

    def fake_detect(rgb, joints, local=False, local_contrast=None, **kwargs):
        if local_contrast == 20:
            return [full]
        return []

    with patch("policy.scripted.perception.view_settled", return_value=True), \
         patch("policy.scripted.skill_hole._rgb", return_value=np.zeros((10, 10, 3), np.uint8)), \
         patch("policy.scripted.perception.detect_parts", side_effect=fake_detect), \
         patch.object(run, "_grasp") as grasp_fn:
        run._look({}, np.zeros(6), 1.0)
    grasp_fn.assert_called_once()
    assert grasp_fn.call_args.args[0]["length"] == 0.122


def test_closeup_recovers_full_bolt_when_local_threshold_only_sees_fragments():
    import numpy as np

    policy = Mock(fixture=(0.55, 0, 0))
    fragment = {"xy": (0.55, -0.55), "length": 0.060, "axis_yaw": 0.8, "head_yaw": 0.8}
    full = {"xy": (0.52, -0.52), "length": 0.125, "width": 0.046, "hole": 0.0, "cut": False,
            "axis_yaw": 2.4, "head_yaw": -0.74}
    run = HoleRun(policy, {"part": fragment, "seat": "bore_m30"})
    run.look_q = np.zeros(6)

    with patch("policy.scripted.skill_hole._rgb"), \
         patch("policy.scripted.perception.detect_parts", side_effect=[[], [], [full]]), \
         patch.object(run, "_grasp") as grasp:
        run._look({}, np.zeros(6), 1.0)
    grasp.assert_called_once_with(full)


def test_laydown_reacquisition_rejects_compact_nuts_and_known_nut_fragments():
    policy = Mock(fixture=(0.55, 0, 0))
    bolt = {"xy": (0.57, -0.28), "length": 0.052, "width": 0.018, "hole": 0.0}
    nut = {"xy": (0.55, -0.32), "length": 0.053, "width": 0.028, "hole": 0.0}
    nut_fragment = {"xy": (0.65, -0.27), "length": 0.052, "width": 0.017, "hole": 0.0}
    run = HoleRun(policy, {"part": bolt, "seat": "bore_m16", "known_nuts": [(0.63, -0.265)]})
    run.lay_xy = bolt["xy"]

    assert run._lay_candidates([nut, nut_fragment, bolt], 0.10) == [bolt]


def test_carry_clears_fixture_rejects_low_tip_in_footprint():
    import numpy as np
    from policy.scripted.skill_hole import _carry_clears_fixture

    fixture = (0.55, 0.0, 0.0)
    # gripperframe at (0.55, 0.0, 0.02) with +z down, +x up -> grasp at z=0.02-0.12=-0.10, tip even lower
    T_low = np.eye(4)
    T_low[:3, 3] = [0.55, 0.0, 0.02]
    T_low[:3, 0] = [0.0, 0.0, 1.0]
    T_low[:3, 2] = [1.0, 0.0, 0.0]

    T_high = T_low.copy()
    T_high[:3, 3] = [0.55, 0.0, 0.25]

    with patch("policy.scripted.geom.gripperframe", return_value=T_low):
        assert _carry_clears_fixture([np.zeros(6)], fixture, d=0.12, below=0.11, sigma=1.0) is False
    with patch("policy.scripted.geom.gripperframe", return_value=T_high):
        assert _carry_clears_fixture([np.zeros(6)], fixture, d=0.12, below=0.11, sigma=1.0) is True


def test_lay_down_moves_the_tilted_pads_clear_of_the_fixture():
    import math

    from policy.scripted import perception

    fixture = (0.598, 0.043, math.radians(-75))
    stationary = [(0.628, -0.314), (0.473, -0.429), (0.771, -0.178)]
    grasp, tall = skill_hole_i14.plan_upright_grasp(
        perception.SURVEY_Q, {"xy": (0.717, -0.084)}, "bore_m16", fixture, leaning=True,
    )
    lay = skill_hole_i14.plan_lay_down(grasp[-1][0], tall, "bore_m16", fixture, stationary)
    assert lay
    release = skill_hole_i14.geom.gripperframe(next(q for q, grip in lay if grip == 1.0))
    points = skill_hole_i14._GRIPPER_PTS @ release[:3, :3].T + release[:3, 3]
    for point in points:
        if point[2] < skill_hole_i14.BLOCK_TOP_Z + skill_hole_i14.PAD_CLEAR:
            assert skill_hole_i14.fixture_gap(fixture, point[:2]) >= skill_hole_i14.PAD_CLEAR


def test_standing_tray_only_places_after_confirming_shank_regrasp():
    policy = Mock(queue=[])
    run = HoleRun(policy, {"part": {"length": 0.12}, "seat": "tray", "pose": "standing"})
    run.info = {"bore": "bore_m30"}

    with patch.object(run, "_release_and_survey") as retry, \
         patch("policy.scripted.skill_hole.plan_stand_in_tray", return_value=[([0] * 6, 1.0)]) as place:
        run._tray_grasp(None, None, 0.405)
        retry.assert_called_once_with("tray regrasp did not catch the shank")
        place.assert_not_called()

        run._tray_grasp(None, None, 0.26)
        place.assert_called_once()
        assert run.info["seat"] == "tray"
        assert run.state == "done"


def test_short_bolt_tray_planner_retries_only_if_nominal_wrist_has_no_candidate():
    import numpy as np

    from policy.scripted import skill_hole_i14 as stand

    q = np.zeros(6)
    q_release = np.ones(6)
    fixture = (0.55, 0.0, 0.0)
    for bore, nominal_safe, plan_expected, expected_seeds in (
        ("bore_m16", True, True, [q]),
        ("bore_m16", False, True, [q, stand.STAND_WRIST_FLIP]),
        ("bore_m24", False, True, [q, stand.STAND_WRIST_FLIP]),
        ("bore_m30", False, False, [q]),
    ):
        info = {"bore": bore, "d": 0.1277, "sigma": 1.0}

        def solve(_, _rotation, seed, **_kwargs):
            return q_release if nominal_safe or not np.array_equal(seed, q) else None

        with patch.object(stand, "STAND_LY", (0.0,)), patch.object(stand, "STAND_DPSI", (0,)), \
             patch.object(stand.motion, "cart_path", return_value=[q]), \
             patch.object(stand.ik, "solve", side_effect=solve) as release_ik, \
             patch.object(stand, "_safe", return_value=True), \
             patch.object(stand, "_stand_deficit", return_value=0.0), \
             patch.object(stand, "_final_qs", return_value=[q_release]), \
             patch.object(stand, "_chain", return_value=([q_release], [], [], [q_release])):
            plan = stand.plan_tray_stand(q, info, fixture)

        assert (plan is not None) is plan_expected
        np.testing.assert_array_equal([call.args[2] for call in release_ik.call_args_list],
                                      np.repeat(expected_seeds, 2, axis=0))


def test_tallcheck_treats_unclosed_gripper_as_empty():
    import numpy as np

    policy = Mock(queue=[], episode=0)
    policy._last_q.return_value = np.zeros(6)
    bolt = {"xy": (0.74, -0.21), "length": 0.055, "width": 0.024, "hole": 0.0}
    run = HoleRun(policy, {"part": bolt, "seat": "bore_m16"})
    run.tall = {"h_tip": 0.038, "mode": "standing", "xy": bolt["xy"], "z": 0.05, "R": np.eye(3)}

    with patch("policy.scripted.skill_hole.plan_open_rise", return_value=[]), \
         patch("policy.scripted.skill_hole.plan_lay_down") as lay_fn, \
         patch.object(run, "_begin_look") as look_fn:
        run._tallcheck({}, np.zeros(6), 1.0)
    lay_fn.assert_not_called()
    look_fn.assert_called_once()


def test_wrong_part_release_preserves_lay_xy_and_blacklists_decoy():
    import numpy as np

    policy = Mock(fixture=(0.55, 0, 0), queue=[], episode=0, _hole_tries=None)
    policy._last_q.return_value = np.zeros(6)
    bolt = {"xy": (0.70, -0.22), "length": 0.056, "width": 0.022, "hole": 0.0}
    decoy = {"xy": (0.81, -0.215), "length": 0.053, "width": 0.022, "hole": 0.0}
    run = HoleRun(policy, {"part": bolt, "seat": "bore_m16"})
    run.lay_xy = np.asarray((0.72, -0.20), float)
    run.det = decoy
    run.info = {"xy": decoy["xy"], "z": 0.0, "R": np.eye(3)}

    with patch("policy.scripted.skill_hole.plan_release", return_value=[]), \
         patch("policy.scripted.motion.joint_path", return_value=[]):
        run._release_and_survey("wrong size", wrong_part=True)
    assert tuple(run.lay_xy) == (0.72, -0.20)
    assert run._lay_candidates([decoy, bolt], 0.12) == [bolt]


def test_resurvey_widens_search_and_rechecks_upright_bolt():
    import numpy as np
    from policy.scripted import perception

    policy = Mock(fixture=(0.55, 0, 0), queue=[], episode=0, _hole_laid=None)
    policy._last_q.return_value = np.zeros(6)
    slid = {"xy": (0.68, -0.24), "length": 0.084, "width": 0.036, "hole": 0.0}
    run = HoleRun(policy, {"part": slid, "seat": "bore_m24"})
    run.lay_xy = np.asarray((0.89, -0.32), float)

    fake_tall = {"mode": "standing", "h_tip": 0.05, "xy": slid["xy"]}
    with patch("policy.scripted.skill_hole._rgb", return_value=np.zeros((10, 10, 3), np.uint8)), \
         patch("policy.scripted.perception.detect_parts", return_value=[slid]), \
         patch("policy.scripted.skill_hole.plan_upright_grasp", return_value=([], fake_tall)) as upright_fn:
        run._resurvey({}, np.asarray(perception.SURVEY_Q), 1.0)
    upright_fn.assert_called_once()
    assert run.state == "tallcheck"


def test_laylook_soft_contrast_recovers_truncated_laid_bolt():
    import numpy as np

    policy = Mock(fixture=(0.55, 0, 0), queue=[], episode=0)
    short = {"xy": (0.68, -0.46), "length": 0.051, "width": 0.021, "hole": 0.0, "cut": False, "head_yaw": -2.6}
    full = {"xy": (0.684, -0.427), "length": 0.112, "width": 0.042, "hole": 0.0, "cut": False, "head_yaw": -1.66}
    run = HoleRun(policy, {"part": short, "seat": "bore_m24"})
    run.look_q = np.zeros(6)
    run.lay_xy = np.asarray((0.684, -0.412), float)

    def fake_detect(rgb, joints, local=False, local_contrast=None, **kwargs):
        return [full] if local_contrast == 20 else [short]

    with patch("policy.scripted.skill_hole._rgb", return_value=np.zeros((10, 10, 3), np.uint8)), \
         patch("policy.scripted.perception.detect_parts", side_effect=fake_detect), \
         patch.object(run, "_grasp") as grasp_fn:
        run._laylook({}, np.zeros(6), 1.0)
    grasp_fn.assert_called_once()
    assert grasp_fn.call_args.args[0]["length"] == 0.112
