import json
from importlib.util import find_spec
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np
from mxf.evidence import twin_trace, twin_gripper_response


class RoboTwinRegressions(unittest.TestCase):
    def test_robotwin_native_friction_and_support_of_a_free_body(self):
        from motrixsim import SceneData, msd
        from mxf.benchmarks.robotwin.surfaces import ContactMaterials

        def shape(mu, restitution):
            material = SimpleNamespace(static_friction=mu, dynamic_friction=mu, restitution=restitution)
            return SimpleNamespace(physical_material=material, contact_offset=.01, rest_offset=0.)

        world = msd.from_str('<mujoco><option timestep=".004"/><worldbody><geom name="floor" type="plane" size="2 2 .1"/>'
                             '<body name="box" pos="0 0 .025"><freejoint/><geom name="foot" type="box" size=".025 .025 .025"'
                             ' mass=".05"/></body></worldbody></mujoco>')
        surfaces = ContactMaterials()
        hierarchy = world.hierarchy
        ground, bodies = hierarchy.geoms, hierarchy.bodies
        link = bodies[0].link
        box = link.geoms
        surfaces.bind(ground[0], shape(.5, 0.), "floor")
        surfaces.bind(box[0], shape(.3, .1), "box")
        link.geoms = box
        bodies[0].link = link
        hierarchy.geoms, hierarchy.bodies = ground, bodies
        world.hierarchy = hierarchy
        surfaces.configure_pairs(world)
        model = msd.build(world)
        receipt = surfaces.readback(world, model)
        self.assertEqual((receipt["compiled_colliders"], receipt["authored_mixed_pairs"]), (2, 1))
        data = SceneData(model)
        for _ in range(2000):
            model.step(data)
        self.assertAlmostEqual(float(data.dof_pos[2]), .025, delta=.0007)
        velocity = data.dof_vel.copy()
        velocity[0] = 2.
        data.reset(model, data.dof_pos.copy(), velocity, forward_kinematic=True)
        for _ in range(25):
            model.step(data)
        self.assertAlmostEqual((2. - data.dof_vel[0]) / .981, .4, delta=.035)

    @unittest.skipUnless(find_spec("transforms3d"), "requires the RoboTwin runtime")
    def test_compiled_cover_uses_native_shape_frame_and_each_solver_box(self):
        from motrixsim import SceneData, msd
        from mxf.benchmarks.robotwin.conformance import compiled_convex_cover
        from mxf.benchmarks.robotwin.surfaces import hull_key, small_convex_cover

        vertices = np.array([[0., 0., 0.], [.008, 0., 0.], [0., .001, 0.], [0., 0., .004]])
        faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
        shape = SimpleNamespace(vertices=vertices, triangles=faces, scale=1., get_collision_groups=lambda: [1, 1, 0, 0])
        native = SimpleNamespace(p=np.array([.2, .1, .8]), q=np.array([.5, .5, .5, .5]))
        geom = msd.Geometry()
        geom.name, geom.position, geom.orientation = "hull", native.p, native.q[[1, 2, 3, 0]]
        boxes, receipt = small_convex_cover(geom, hull_key(vertices, faces), vertices, faces)
        world = msd.from_str("<mujoco><worldbody/></mujoco>")
        hierarchy = world.hierarchy
        hierarchy.geoms = boxes
        world.hierarchy = hierarchy
        model = msd.build(world)
        engine = SimpleNamespace(model=model, data=SceneData(model), collision_covers={"hull": receipt})
        measured = compiled_convex_cover(engine, "hull", shape, native, model.low.colliders)
        self.assertEqual(measured["checked_surface_points"], len(vertices) + len(faces))
        native.p[0] += .001
        with self.assertRaisesRegex(ValueError, "extent"):
            compiled_convex_cover(engine, "hull", shape, native, model.low.colliders)

    @unittest.skipUnless(find_spec("h5py"), "Install the RoboTwin recording runtime")
    def test_twin_frames_keep_actions_aligned_with_the_preceding_observation(self):
        import h5py
        from mxf.benchmarks.robotwin.task import CAMERAS, FrameRecording

        joints = [SimpleNamespace(name=str(i)) for i in range(12)]
        robot = SimpleNamespace(left_entity=SimpleNamespace(get_active_joints=lambda: joints),
                                left_arm_joints=joints[:6], right_arm_joints=joints[6:])
        cameras = {name: {"intrinsic_cv": np.eye(3, dtype=np.float32)} for name in CAMERAS}
        extrinsics = {name: np.eye(4)[:3] for name in CAMERAS}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with h5py.File(folder / "recording.h5", "x") as data:
                frames = FrameRecording(data, robot, 0.01, cameras)
                for step in (0, 5, 7):
                    frames.append({"step": step, "position_targets": np.arange(12) + step, "gripper_commands": [.2, .8]},
                                  {n: np.full((16, 16, 3), step, dtype=np.uint8) for n in cameras}, extrinsics)
                frames.publish(folder, "test instruction", "independent_policy", 5)
            with h5py.File(folder / "episode.h5") as data:
                np.testing.assert_array_equal(data["step"][:], [0, 5, 7])
                np.testing.assert_array_equal(data["action_observation_step"][:], [0, 5])
                np.testing.assert_array_equal(data["actions"][:], data["joint_action/vector"][1:])
                self.assertEqual(data["actions"][1, 0], 7)
                self.assertEqual(data["actions"][1, 6], .2)
                self.assertEqual(int(data["observation/head_camera/rgb"][2, 0, 0, 0]), 7)

    def test_twin_expert_contact_uses_actual_fixed_task_body_and_excludes_clutter(self):
        from mxf.evidence import expert_contact_ids
        shape = "scene_4_050_bell_collision_3"
        bindings = {"fingers": ["fl_link8_finger_geom_0"], "actors": {"37": {"name": "050_bell", "shapes": [shape]}}}
        finger, = bindings["fingers"]
        row = {"gripper_contacts": [[finger, shape], [finger, "scene_9_decoy_collision_0"]],
               "actors": {}, "gripper_task_contacts": [[finger, shape, "37"]]}
        self.assertEqual(expert_contact_ids(bindings, row), {"37_050_bell"})
        for invalid in ([finger, "scene_9_decoy_collision_0", "37"], [finger, shape, "38"], ["tool", shape, "37"]):
            with self.assertRaises(ValueError):
                expert_contact_ids(bindings, {**row, "gripper_task_contacts": [invalid]})
        with self.assertRaises(ValueError):
            expert_contact_ids(bindings, {**row, "gripper_contacts": []})

    def test_twin_expert_angle_query_preserves_the_default_episode_score(self):
        from mxf.benchmarks.robotwin.task import Episode
        episode = Episode.__new__(Episode)
        episode.original_success = lambda target=.6: .65 >= target
        episode.row = {"success": None}
        self.assertTrue(episode.check_success())
        self.assertFalse(episode.check_success(target=.7))
        self.assertFalse(episode.check_success(.7))
        self.assertTrue(episode.row["success"])

    def test_robotwin_duplicate_action_and_swapped_arms_rejected(self):
        eye = {"shape": [240, 320, 3], "orientation": "upright", "dtype": "uint8", "sha256": "a" * 64}
        obs = {"profile": "robotwin-aloha-agilex-joint.v1", "state": [0] * 14, "instruction": "handover",
               "state_order": ["left_arm_0:6", "left_gripper", "right_arm_0:6", "right_gripper"],
               "state_semantics": "native_joint_drive_targets_and_native_gripper_values",
               "joint_units": "radians", "gripper_units": "native_normalized_open_fraction",
               "images": {n: eye for n in ("cam_high", "cam_left_wrist", "cam_right_wrist")}}
        fwd = {"type": "forward", "action_counter": 0, "observation": obs, "forward": {
            "real_model_forward": True, "index": 1, "identity_sha256": "a" * 64, "actions_sha256": "b" * 64,
            "observation_sha256": "c" * 64, "rng_before": {"implementation": "threefry2x32", "key_data": [0, 0]},
            "rng_after": {"implementation": "threefry2x32", "key_data": [0, 1]}}}
        act = {"type": "action", "action_counter": 1, "target": [0] * 14, "physics_step": 11, "success": False}
        result = {"policy_identity": "a" * 64, "instruction": "handover", "success": False,
                  "policy_action_count": 1, "policy_forwards": 1}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "steps.jsonl"
            def evaluate(rows):
                path.write_text("".join(json.dumps(r) + "\n" for r in rows))
                return twin_trace(path, result)
            self.assertEqual(evaluate([fwd, act])["actions"], 1)
            with self.assertRaises(ValueError):
                evaluate([fwd, act, act])
            obs["state_order"].reverse()
            with self.assertRaises(ValueError):
                evaluate([fwd, act])

    def test_robotwin_passes_only_if_each_mimic_finger_moves_toward_the_command(self):
        embodiment = {"gripper_scale": [0, 1], "grippers": [
            {"base": "l", "mimic": [["lm", 1, 0]]}, {"base": "r", "mimic": [["rm", -1, 0]]}]}
        probe = {"joint_order": ["l", "lm", "r", "rm"], "drive_position": [.65, .65, .65, -.65],
                 "initial": [1, 1, 1, -1], "final": [.8, .8, .8, -.8]}
        manifest = {"runs": [{"result": {"physics_backend": b, "short_control_probe": probe}} for b in ("sapien", "motrixsim")]}
        self.assertEqual(len(twin_gripper_response(manifest, embodiment)["motrixsim"]), 4)
        probe["final"][-1] = -1
        with self.assertRaises(ValueError):
            twin_gripper_response(manifest, embodiment)
