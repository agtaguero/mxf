import json
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import numpy as np
from mxf.evidence import twin_trace, twin_gripper_response


class RoboTwinRegressions(unittest.TestCase):
    @unittest.skipUnless(find_spec("sapien"), "requires the RoboTwin runtime")
    def test_visible_marker_without_rigid_body_keeps_pose_color_and_no_collision(self):
        from sapien import Pose, render
        from mxf.benchmarks.robotwin.scene import RigidScene

        points = np.eye(3, dtype=np.float32)
        material = SimpleNamespace(base_color=[1., 0., 0., 1.], roughness=.5, metallic=0., base_color_texture=None)
        part = SimpleNamespace(vertices=points, triangles=[[0, 1, 2]], material=material,
                               get_vertex_normal=lambda: points, get_vertex_uv=lambda: np.zeros((3, 2), np.float32))
        shape = SimpleNamespace(parts=[part], local_pose=Pose([0., 0., .005]))

        def entity(number, visibility, rigid):
            visual = Mock(spec=render.RenderBodyComponent, visibility=visibility, render_shapes=[shape])
            visual.entity = SimpleNamespace(per_scene_id=number, name="box", pose=Pose([.1, -.2, .74]),
                                            components=[visual], find_component_by_type=lambda _: rigid)
            return visual.entity

        engine = RigidScene.__new__(RigidScene)
        engine.scene = SimpleNamespace(entities=[entity(1, 1., None), entity(2, 0., None), entity(3, 1., object())])
        engine.meshes, engine.materials = {}, {}
        body, = engine.fixed_visual_bodies()
        self.assertIsNone(body.free)
        np.testing.assert_allclose(body.link.local_translation, [.1, -.2, .74])
        geom, = body.link.geoms
        self.assertEqual((geom.collision_mask.collide_group, geom.collision_mask.collide_with), (0, 0))
        np.testing.assert_allclose(geom.position, [0., 0., .005])
        np.testing.assert_equal(engine.materials[geom.visual.material].color, material.base_color)

    @unittest.skipUnless(find_spec("motrixsim") and version("motrixsim-core") == "0.10.1", "requires RoboTwin's MotrixSim 0.10.1 cameras")
    def test_wrist_camera_follows_its_link_and_head_stays_fixed(self):
        import motrixsim as mx
        from motrixsim import msd
        from mxf.benchmarks.robotwin.scene import RigidScene

        world = msd.from_str('<mujoco><worldbody><body name="arm"><joint type="hinge" axis="0 0 1"/>'
                             '<geom type="box" size=".05 .02 .02"/></body></worldbody></mujoco>')
        spec = {"size": [32, 24], "near": .01, "far": 10., "fovy": 45.,
                "pose_wxyz": np.array([.1, 0, 0, 1., 0, 0, 0])}
        hierarchy = world.hierarchy
        body, = hierarchy.bodies
        link = body.link
        link.cameras = [RigidScene.camera({**spec, "mount": "arm"}, "wrist")]
        body.link = link
        hierarchy.bodies = [body]
        hierarchy.cameras = [RigidScene.camera({**spec, "mount": None}, "head")]
        world.hierarchy = hierarchy
        model = world.build()
        data = mx.SceneData(model)
        for angle in (0., .7):
            data.reset(model, [angle], [0.], forward_kinematic=True)
            poses = {cam.name: cam.get_pose(data) for cam in model.cameras}
            np.testing.assert_allclose(poses["head"], [.1, 0, 0, 0, 0, 0, 1], atol=1e-6)
            np.testing.assert_allclose(poses["wrist"][:3], [.1 * np.cos(angle), .1 * np.sin(angle), 0], atol=1e-6)
            orientation = [0, 0, np.sin(angle / 2), np.cos(angle / 2)]
            self.assertAlmostEqual(abs(float(poses["wrist"][3:] @ orientation)), 1., places=6)

    @unittest.skipUnless(find_spec("sapien"), "requires the RoboTwin runtime")
    def test_embedded_base_color_reaches_render_material_with_its_pixels_and_uv(self):
        from motrixsim import msd
        from PIL import Image
        from mxf.benchmarks.robotwin.scene import RigidScene

        pixels = np.array([[[201, 17, 31, 255], [11, 71, 153, 72]]], dtype=np.uint8)
        bitmap = SimpleNamespace(filename="", width=2, height=1, is_srgb=True, download=Mock(return_value=pixels))
        material = SimpleNamespace(base_color=[1.] * 4, roughness=.5, metallic=0., base_color_texture=bitmap)
        points = np.eye(3, dtype=np.float32)
        uv = np.tile([.75, .5], (3, 1)).astype(np.float32)
        part = SimpleNamespace(vertices=points, triangles=[[0, 1, 2]], material=material,
                               get_vertex_normal=lambda: points, get_vertex_uv=lambda: uv)
        shape = SimpleNamespace(parts=[part, part], local_pose=SimpleNamespace(p=[0., 0., 0.], q=np.array([1., 0., 0., 0.])))
        with tempfile.TemporaryDirectory() as tmp:
            engine = RigidScene.__new__(RigidScene)
            engine.output, engine.embedded_textures = Path(tmp), []
            engine.textures, engine.meshes, engine.materials, engine.texture_sources = {}, {}, {}, {}
            engine.texture_without_uv = set()
            geoms = list(engine.visual_shapes(shape, "stapler"))
            (path, srgb), = engine.texture_sources
            self.assertTrue(srgb)
            bitmap.download.assert_called_once()
            with Image.open(path) as image:
                np.testing.assert_array_equal(image, pixels)
            for geom in geoms:
                name = engine.materials[geom.visual.material].texture_name
                self.assertEqual(Path(engine.textures[name].source.value), path)
                self.assertEqual(engine.textures[name].color_space, msd.ColorSpace.Srgb)
                np.testing.assert_array_equal(engine.meshes[geom.name].source.value["data"].texcoord, uv)
            material.base_color_texture = SimpleNamespace(filename=str(path), is_srgb=False)
            linear, _ = engine.visual_shapes(shape, "linear")
            name = engine.materials[linear.visual.material].texture_name
            self.assertEqual(engine.textures[name].color_space, msd.ColorSpace.Linear)
            self.assertNotEqual(engine.texture_sources[path, True], engine.texture_sources[path, False])

    def test_reset_accepts_antipodal_quaternions_and_detects_pose_changes(self):
        from mxf.benchmarks.robotwin.reset import check_reset

        def row(pose):
            return {"step": 0, "joint_position": [], "joint_velocity": [], "position_targets": [],
                    "velocity_targets": [], "gripper_commands": [1., 1.], "actors": {"seal": pose},
                    "actor_velocities": {"seal": [0.] * 6}}

        native = row([.1, .2, .3, 0., .6, -.8, 0.])
        check_reset(native, row([.1, .2, .3, 0., -.6, .8, 0.]))
        for changed in ([.101, .2, .3, 0., -.6, .8, 0.], [.1, .2, .3, 0., -.6, -.8, 0.],
                        [.1, .2, .3, 0., 0., 0., 0.]):
            with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, "seal"):
                check_reset(native, row(changed))

    def test_reset_checks_measured_speed_drive_targets_and_gripper_commands(self):
        from mxf.benchmarks.robotwin.reset import check_reset
        native = dict(step=0, actors={}, joint_position=[.2], joint_velocity=[.1], position_targets=[.3],
                      velocity_targets=[.4], gripper_commands=[1., 1.])
        for field in ("joint_velocity", "position_targets", "velocity_targets", "gripper_commands"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                check_reset(native, {**native, field: [0.] * len(native[field])})
            with self.subTest(missing=field), self.assertRaisesRegex(ValueError, field):
                check_reset(native, {k: v for k, v in native.items() if k != field})

    @unittest.skipUnless(find_spec("sapien"), "requires the RoboTwin runtime")
    def test_replay_rejects_different_articulation_angles_and_velocities(self):
        import sapien
        from mxf.benchmarks.robotwin.episode import Episode
        from mxf.benchmarks.robotwin.reset import check_reset
        from mxf.records import write_json

        scene = sapien.Scene([sapien.physx.PhysxCpuSystem()])
        def articulation(name):
            builder = scene.create_articulation_builder()
            root = builder.create_link_builder()
            root.set_name("base")
            root.add_box_collision(half_size=[.1] * 3)
            lid = builder.create_link_builder(root)
            lid.set_name("lid")
            lid.set_joint_name("hinge")
            lid.set_joint_properties("revolute", [[-1., 1.]], sapien.Pose(), sapien.Pose())
            lid.add_box_collision(half_size=[.1] * 3)
            actor = builder.build(fix_root_link=True)
            actor.set_name(name)
            return actor

        arm, laptop = articulation("robot"), articulation("laptop")
        robot = SimpleNamespace(left_entity=arm, left_gripper=[], right_gripper=[], left_gripper_val=0,
                                right_gripper_val=0, get_left_tcp_pose=lambda: [], get_right_tcp_pose=lambda: [])
        def sample(position, velocity):
            laptop.set_qpos([position])
            laptop.set_qvel([velocity])
            env = SimpleNamespace(scene=scene, robot=robot, check_success=lambda: False)
            episode = Episode(env, None, "sapien", None, None)
            episode.record(*episode.commands())
            return episode

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            native = sample(.2, 0.)
            write_json(folder / "result.json", {"task": "open_laptop", "seed": 7, "configuration": "clean",
                                                "joint_order": ["hinge"], "steps": 0})
            write_json(folder / "steps.json", [native.first_row])
            def replay(episode):
                _, rows = episode.paired_rows(folder, "open_laptop", 7, "clean")
                return list(rows)
            self.assertEqual(replay(sample(.2, 0.)), [])
            for pos, vel, field in ((.9, 0., "qpos"), (.2, .1, "qvel")):
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                    replay(sample(pos, vel))
            old = {k: v for k, v in native.first_row.items() if k != "articulations"}
            with self.assertRaisesRegex(ValueError, "Missing RoboTwin articulation"):
                check_reset(old, old)
            check_reset({**old, "actors": {}, "actor_velocities": {}}, {**old, "actors": {}, "actor_velocities": {}})

    @unittest.skipUnless(find_spec("sapien"), "requires the RoboTwin runtime")
    def test_free_actor_velocities_are_read_from_each_physics_engine(self):
        import sapien
        import motrixsim as mx
        from mxf.benchmarks.robotwin.episode import Episode
        from mxf.benchmarks.robotwin.scene import RigidScene
        from mxf.benchmarks.robotwin.reset import check_reset

        scene = sapien.Scene([sapien.physx.PhysxCpuSystem()])
        builder = scene.create_actor_builder()
        builder.add_box_collision(half_size=[.02] * 3, pose=sapien.Pose([.03, 0, 0]))
        block = builder.build(name="block")
        body = block.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        arm_builder = scene.create_articulation_builder()
        arm_builder.create_link_builder().set_name("base")
        arm = arm_builder.build(fix_root_link=True)
        robot = SimpleNamespace(left_entity=arm, left_gripper=[], right_gripper=[], left_gripper_val=1.,
                                right_gripper_val=1., get_left_tcp_pose=lambda: [], get_right_tcp_pose=lambda: [])
        env = SimpleNamespace(scene=scene, robot=robot, check_success=lambda: False)
        def sample(engine):
            ep = Episode(env, engine, "sapien", None, None)
            ep.record(*ep.commands())
            return ep.first_row

        # A quarter-turn places the object's COM offset on the world Y axis.
        block.set_pose(sapien.Pose([0., 0., 0.], [.5**.5, 0., 0., .5**.5]))
        body.angular_velocity = [0., 0., .5]
        body.linear_velocity = [.5, 0., 0.]
        native = sample(None)
        engine = RigidScene.__new__(RigidScene)
        engine.model = mx.load_mjcf_str('<mujoco><worldbody><body name="block"><freejoint/>'
                                        '<geom type="box" pos=".03 0 0" size=".02 .02 .02"/></body></worldbody></mujoco>')
        engine.data = mx.SceneData(engine.model)
        base, = engine.model.floating_bases
        engine.free_bases = {block.per_scene_id: base}
        engine.sync_task_state = lambda: None
        engine.contacts = lambda: []
        base.set_rotation(engine.data, [0, 0, .5**.5, .5**.5])
        base.set_local_angular_velocity(engine.data, [0., 0., .5])
        base.set_global_linear_velocity(engine.data, [.515, 0., 0.])
        engine.model.forward_kinematic(engine.data)
        check_reset(native, sample(engine))
        for linear, angular in (([0., 0., 0.], [0., 0., .5]), ([.515, 0., 0.], [0., 0., 0.])):
            base.set_global_linear_velocity(engine.data, linear)
            base.set_local_angular_velocity(engine.data, angular)
            with self.assertRaisesRegex(ValueError, "velocity"):
                check_reset(native, sample(engine))
        with self.assertRaisesRegex(ValueError, "Missing RoboTwin actor velocity"):
            check_reset(native, {k: v for k, v in native.items() if k != "actor_velocities"})

    @unittest.skipUnless(find_spec("sapien"), "requires the RoboTwin runtime")
    def test_policy_and_recording_sample_native_lights_once_per_observation(self):
        from motrixsim import msd
        from mxf.benchmarks.robotwin.episode import Episode
        from mxf.benchmarks.robotwin.scene import RigidScene

        rng = np.random.RandomState(100019)
        env = SimpleNamespace(crazy_random_light=rng.rand() < .02, ambient_light=[.5] * 3)
        self.assertTrue(env.crazy_random_light)
        env.robot = SimpleNamespace(get_left_arm_jointState=lambda: [0., 0.], get_right_arm_jointState=lambda: [0., 0.])
        world = msd.from_str('<mujoco><worldbody><light name="sun" directional="true"/></worldbody></mujoco>')
        engine = RigidScene.__new__(RigidScene)
        engine.aloha, engine.scene = SimpleNamespace(world=world), env
        samples = []

        def sample():
            env.sun = rng.rand(3)
            env.ambient_light = np.clip(env.ambient_light + rng.rand(3) * .2 - .1, 0, 1)
            samples.append(np.array([env.sun, env.ambient_light]))

        def lights():
            light = world.hierarchy.lights[0]
            light.color = env.sun
            return [light]

        from unittest.mock import patch
        from mxf.benchmarks.robotwin.rendering import RelitScene

        env._update_render = sample
        engine.convert_lights = lights
        engine.model = SimpleNamespace(link_names=["base"], get_link_poses=lambda data: [np.array([0, 0, 0, 0, 0, 0, 1])])
        engine.data, engine.cameras = object(), {"head_camera": {}}
        engine.camera_models = {"head_camera": SimpleNamespace(get_pose=lambda data: np.array([0., 0, 0, 0, 0, 0, 1]))}
        episode = Episode.__new__(Episode)
        episode.env, episode.engine, episode.rgb_renderer = env, engine, "motrixsim"
        episode.row, episode.frames = {}, Mock()
        engine.relit = RelitScene.__new__(RelitScene)
        last = {}

        def render(argv, **kwargs):
            request = Path(argv[-2])
            state = json.loads((request / "state.json").read_bytes())
            last["head_camera"] = np.array([state["lights"][0]["color"], state["ambient"]])
            np.savez(request / "rgb.npz", **last)

        engine.frames = lambda: last
        worker = Mock(side_effect=render)
        with tempfile.TemporaryDirectory() as tmp, patch("mxf.benchmarks.robotwin.rendering.subprocess", run=worker):
            engine.relit.folder = Path(tmp)
            first = episode.motrix_observation()["observation"]["head_camera"]["rgb"]
            episode.capture()
            second = episode.frames.append.call_args.args[1]["head_camera"]
            self.assertEqual(len(samples), 2)
            np.testing.assert_allclose(first, samples[0])
            np.testing.assert_allclose(second, samples[1])
            self.assertFalse(np.allclose(first, second))

            env.crazy_random_light = False
            np.testing.assert_allclose(episode.motrix_frames()["head_camera"], second)
            self.assertEqual(len(samples), 2)
            self.assertEqual(worker.call_count, 2)
            self.assertEqual(list(Path(tmp).iterdir()), [])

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
