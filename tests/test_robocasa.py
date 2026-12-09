import json
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image


class RoboCasaRegressions(unittest.TestCase):
    def test_sink_water_uses_native_radius_and_hides_each_inactive_visual(self):
        from types import SimpleNamespace
        from mxf.benchmarks.robocasa.water import SinkWater

        for initial_radius in (.01, .0075):
            with self.subTest(initial_radius=initial_radius):
                tree = ET.fromstring(f'<body><geom group="1"/><body name="spout"><site type="cylinder" '
                                     f'name="sink_water" size="{initial_radius} .12" pos="0 0 -.1" '
                                     f'rgba=".2 .5 1 .5"/></body></body>')
                water = SinkWater()
                water.bind(tree, ["sink_handle_joint", "unrelated_joint"], coffee_group=7)
                visible = {}
                renderer = SimpleNamespace(opt=SimpleNamespace(set_group_vis=visible.__setitem__))
                geoms = {int(g.get("group")): g for g in tree.find("body").findall("geom")}
                self.assertEqual(len(geoms), 3)
                self.assertFalse({0, 1, 7} & geoms.keys())
                self.assertEqual(water.state["sink_water"], {"alpha": .5, "radius": initial_radius})
                self.assertEqual(tree.find(".//site").get("rgba").split()[-1], "0")
                for geom in geoms.values():
                    self.assertEqual([geom.get(k) for k in ("contype", "conaffinity", "mass", "pos")],
                                     ["0", "0", "0", "0 0 -.1"])
                for alpha, radius in ((0, .01), (.5, .0075), (.5, .01), (0, .01)):
                    water.state["sink_water"] = {"alpha": alpha, "radius": radius}
                    water.show(renderer)
                    sizes = [float(geoms[g].get("size").split()[0]) for g, on in visible.items() if on]
                    np.testing.assert_allclose(sizes, [radius] if alpha else [])

    def test_pair_checks_policy_input_instruction_and_horizon(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from mxf.benchmarks.robocasa.run import execute
        with tempfile.TemporaryDirectory() as tmp, patch("mxf.benchmarks.robocasa.run.run"):
            folder = Path(tmp)
            args = SimpleNamespace(task="OpenDrawer", split="pretrain", seed=7, mode="policy")
            row = dict(task=args.task, split=args.split, seed=7, xml_sha256="xml", initial_state_sha256="state",
                       reset_state_sha256="reset", horizon=750, policy_identity="policy", success=False)
            for name in ("native", "motrixsim"):
                path = folder / name
                path.mkdir()
                (path / "initial.json").write_text(json.dumps({"instruction": "open the drawer"}))
                (path / "result.json").write_text(json.dumps(row))
            self.assertEqual(execute(args, folder)["case"]["horizon"], 750)
            target = folder / "motrixsim"
            (target / "initial.json").write_text(json.dumps({"instruction": "close the drawer"}))
            with self.assertRaisesRegex(ValueError, "instruction"):
                execute(args, folder)
            (target / "initial.json").write_text(json.dumps({"instruction": "open the drawer"}))
            (target / "result.json").write_text(json.dumps({**row, "horizon": 1}))
            with self.assertRaisesRegex(ValueError, "horizon"):
                execute(args, folder)

    def test_cached_preflight_uses_the_requested_checkout_and_environment(self):
        import hashlib
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch
        from mxf.benchmarks.robocasa.diagnostics import preflight
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            overlay = root / ".runtime/overlays/motrix-robotwin"
            overlay.mkdir(parents=True)
            core = overlay / "core.py"
            core.write_text("build = 'one'")
            module = root / "mxf/benchmarks/robocasa/diagnostics/preflight.py"
            module.parent.mkdir(parents=True)
            for package in (module.parent, *list(module.parents)[1:4]):
                (package / "__init__.py").touch()
            module.write_text("import hashlib, core\ndef importer_identity():\n"
                              "    return hashlib.sha256(core.build.encode()).hexdigest()\n")
            args = SimpleNamespace(project_root=root, overlay=overlay, python=Path(sys.executable),
                                   cache=root, timeout=10, output=root, seed=7, reference_scene=None, compare_physics=False)
            receipt = dict(task="OpenDrawer", split="pretrain", seed=7, status="compiled",
                           importer_sha256=hashlib.sha256(b"one").hexdigest())
            (root / "OpenDrawer.pretrain.7.json").write_text(json.dumps(receipt))
            self.assertEqual(preflight.run_case(args, "OpenDrawer", "pretrain"), "compiled")
            lock = root / "locks/robocasa/tasks.json"
            lock.parent.mkdir(parents=True)
            lock.write_text(json.dumps({"tasks": [{"native_id": "OpenDrawer"}]}))
            argv = ["preflight", "sweep", "--project-root", str(root), "--python", sys.executable,
                    "--task", "OpenDrawer", "--split", "pretrain", "--seed", "7", "--cache", str(root),
                    "--output", str(root)]
            with patch.object(sys, "argv", argv), patch.object(preflight, "ensure_budget", return_value=3 * preflight.GIB), \
                    patch("builtins.print") as printed:
                preflight.main()
            printed.assert_called_once_with('{"compiled": 1}', flush=True)
            core.write_text("build = 'two'")
            self.assertNotEqual(preflight.requested_importer(args), receipt["importer_sha256"])
            args.overlay = root / "empty"
            args.overlay.mkdir()
            with self.assertRaisesRegex(RuntimeError, "Cannot identify"):
                preflight.run_case(args, "OpenDrawer", "pretrain")

    def test_preflight_identity_tracks_converter_and_installed_simulator_bytes(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from mxf.benchmarks.robocasa.diagnostics import preflight
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            converter = root / "mxf/runtime/mjcf.py"
            converter.parent.mkdir(parents=True)
            converter.write_text("first")
            binary = Path("simulator.so")
            (root / binary).write_bytes(b"build 1")
            dist = SimpleNamespace(version="1", files=[binary], locate_file=lambda p: root / p, read_text=lambda _: "record")
            with patch.object(preflight, "ROOT", root), patch("importlib.metadata.distribution", return_value=dist):
                initial = preflight.importer_identity()
                converter.write_text("second")
                changed = preflight.importer_identity()
                self.assertNotEqual(initial, changed)
                (root / binary).write_bytes(b"build 2")
                self.assertNotEqual(changed, preflight.importer_identity())

    def test_named_reset_is_bound_to_native_evidence_and_measured_drives(self):
        from copy import deepcopy
        from mxf.benchmarks.robocasa.reset import check_restored, original_reset, reset_digest

        reference = {"xml_sha256": "xml", "initial_state_sha256": "original", "instruction": "open", "horizon": 750, "joints": {
            "drawer": {"qpos": [-.0000065], "qvel": [0.]}}, "initial_ctrl": {"drive": .1234},
            "arm_rest": [.1], "arm_goal_pos": [.2], "arm_goal_ori": np.eye(3).tolist(),
            "gripper_memory": [0.], "base_initial_ori": np.eye(3).tolist()}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            np.savez(folder / "reset-dynamics.npz", native_reset=json.dumps(reference))
            self.assertEqual(original_reset(folder, reference, None), reference)
            for key, value in (("instruction", "close"), ("horizon", 1)):
                with self.subTest(field=key), self.assertRaisesRegex(ValueError, "instruction or horizon"):
                    original_reset(folder, {**reference, key: value}, None)
            for field in ("joints", "initial_ctrl", "arm_goal_pos", "gripper_memory"):
                changed = deepcopy(reference)
                if field == "joints":
                    changed[field]["drawer"]["qpos"] = [-.165]
                elif field == "initial_ctrl":
                    changed[field]["drive"] = .7
                else:
                    changed[field][0] += .2
                changed["reset_state_sha256"] = reset_digest(changed)
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, "original kitchen"):
                    original_reset(folder, changed, None)
        controls = {"drive": np.float32(.1234)}
        check_restored(reference, reference["joints"], controls)
        with self.assertRaisesRegex(ValueError, "qpos"):
            check_restored(reference, {"drawer": {"qpos": [-.165], "qvel": [0.]}}, controls)
        with self.assertRaisesRegex(ValueError, "qvel"):
            check_restored(reference, {"drawer": {"qpos": [-.0000065], "qvel": [float("nan")]}}, controls)
        with self.assertRaisesRegex(ValueError, "actuator command"):
            check_restored(reference, reference["joints"], {"drive": np.float32(.7)})

    def test_preflight_reaps_each_scene_worker_before_the_next_case(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch
        from mxf.benchmarks.robocasa.diagnostics import preflight

        with tempfile.TemporaryDirectory() as tmp, patch.object(preflight, "requested_importer", return_value="fixture"):
            folder = Path(tmp)
            worker = folder / "case-python"
            worker.write_text(f"#!{sys.executable}\n" + """import json, os, sys
from pathlib import Path
assert sys.argv[4] == "case"
Path(sys.argv[sys.argv.index("--output") + 1]).write_text(json.dumps(
    {"status": "compiled", "importer_sha256": "fixture", "worker_pid": os.getpid(),
     "task": sys.argv[sys.argv.index("--task") + 1], "split": sys.argv[sys.argv.index("--split") + 1],
     "seed": int(sys.argv[sys.argv.index("--seed") + 1])}))
""")
            worker.chmod(0o700)
            args = SimpleNamespace(output=folder, python=worker, project_root=folder, cache=folder,
                                   overlay=folder, reference_scene=None, timeout=10, compare_physics=False)
            pids = []
            for seed in (41, 42):
                args.seed = seed
                self.assertEqual(preflight.run_case(args, "OpenDrawer", "pretrain"), "compiled")
                result = json.loads((folder / f"OpenDrawer.pretrain.{seed}.json").read_text())
                pid = result["worker_pid"]
                self.assertFalse(Path(f"/proc/{pid}").exists())
                pids.append(pid)
            self.assertEqual(len(set(pids)), 2)
            dest = folder / "OpenDrawer.pretrain.42.json"
            for field, other in (("task", "NavigateKitchen"), ("split", "target"), ("seed", 7)):
                dest.write_text(json.dumps({**result, field: other}))
                with self.subTest(field=field):
                    self.assertEqual(preflight.run_case(args, "OpenDrawer", "pretrain"), "compiled")
                    current = json.loads(dest.read_bytes())
                    self.assertEqual(current[field], result[field])
                    self.assertNotEqual(current["worker_pid"], result["worker_pid"])
            with patch.object(preflight.subprocess, "run", side_effect=AssertionError("valid cache was rerun")):
                self.assertEqual(preflight.run_case(args, "OpenDrawer", "pretrain"), "compiled")

    def test_headless_reset_keeps_one_render_forward_per_new_simulation(self):
        from contextlib import nullcontext
        import sys
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from mxf.benchmarks.robocasa.diagnostics.preflight import headless_env

        class MujocoEnv:
            def _reset_internal(self):
                self.calls_at_reset.append(self.sim.forward.call_count)

        env = MujocoEnv()
        env.calls_at_reset = []
        env.sim = SimpleNamespace(forward=Mock())
        suite = SimpleNamespace(make=Mock())
        modules = {"robosuite": suite, "robosuite.environments.base": SimpleNamespace(MujocoEnv=MujocoEnv)}

        def make_kitchen(*args, **kwargs):
            env._reset_internal()  # upstream constructor performs the first reset
            return nullcontext(env)

        with patch.dict(sys.modules, modules), patch("mxf.benchmarks.robocasa.sampling.make_kitchen", make_kitchen):
            with headless_env("AirDryFruit", "pretrain", 0) as wrapped:
                wrapped._reset_internal()
                wrapped.sim = SimpleNamespace(forward=Mock())
                wrapped._reset_internal()
        self.assertEqual(env.calls_at_reset, [1, 1, 1])

    def test_referenced_counter_candidates_have_the_same_seeded_order(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch
        from mxf.benchmarks.robocasa.sampling import ordered_counter_regions

        class Counter:
            def get_reset_regions(self, env, ref=None):
                return {f"geom_{i}": region for i, region in enumerate(env)}

        left, right = ({"offset": (x, 0, 1), "size": (.4, .5)} for x in (-.7, .7))
        with patch.dict(sys.modules, {"robocasa.models.fixtures.counter": SimpleNamespace(Counter=Counter)}):
            with ordered_counter_regions():
                for order in ([left, right], [right, left]):
                    self.assertEqual(Counter().get_reset_regions(order, "sink"), {"geom_0": left, "geom_1": right})
                self.assertEqual(Counter().get_reset_regions([right, left])["geom_0"], right)

    def test_official_counter_sampling_preserves_native_order_and_replays_it(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch
        from mxf.benchmarks.robocasa.sampling import ordered_counter_regions, record_counter_regions

        class Counter:
            name = "kitchen-counter"
            def get_reset_regions(self, env, ref=None):
                return {f"geom_{i}": region for i, region in enumerate(env)}

        left, right = ({"offset": [x, 0, 1], "size": [.4, .5]} for x in (-.7, .7))
        with (patch.dict(sys.modules, {"robocasa.models.fixtures.counter": SimpleNamespace(Counter=Counter)}),
              tempfile.TemporaryDirectory() as tmp):
            path = Path(tmp) / "regions.json"
            counter = Counter()
            with record_counter_regions(path):
                native = counter.get_reset_regions([right, left], "sink")
                self.assertIs(native["geom_0"], right)
            recorded = json.loads(path.read_bytes())
            with ordered_counter_regions(replay=recorded):
                self.assertEqual(counter.get_reset_regions([left, right], "sink"), native)
            with self.assertRaisesRegex(ValueError, "Missing"), ordered_counter_regions(replay=recorded):
                pass
            with self.assertRaisesRegex(ValueError, "candidates differ"), ordered_counter_regions(replay=recorded):
                counter.get_reset_regions([left, left], "sink")

    def test_base_commands_follow_heading_and_legacy_forward_axis(self):
        from mxf.benchmarks.robocasa.motrix import base_velocity_command

        action = [.6, -.2, -.4]
        for controller, forward_is_y, expected in (
            ("JOINT_VELOCITY_LEGACY", False, [.2, .6, -.4]),
            ("JOINT_VELOCITY_LEGACY", True, [.6, .2, -.4]),
            ("JOINT_VELOCITY", False, [-.2, -.6, -.4]),
        ):
            with self.subTest(controller=controller, forward_is_y=forward_is_y):
                actual = base_velocity_command(action, np.pi / 2, controller, forward_is_y)
                np.testing.assert_allclose(actual, expected)

    def test_tiny_welded_group_keeps_its_first_moment_in_the_solver_frame(self):
        import motrixsim as mx
        from mxf.benchmarks.robocasa.diagnostics.conformance import compiled_rigid_group
        from mxf.geometry import rigid_group_properties

        model = mx.load_mjcf_str("""<mujoco><worldbody><body name="lever" quat=".92387953 0 0 .38268343">
            <joint type="slide" axis="0 1 0"/><joint pos=".04 -.02 .1" axis="1 0 0"/>
            <inertial mass="3e-8" pos=".12 .02 -.03" diaginertia="2e-11 3e-11 4e-11"/>
            <geom type="box" size=".01 .01 .01"/><body name="trim" pos=".08 -.03 .05">
            <inertial mass="1e-8" pos=".01 .02 .03" diaginertia="1e-11 1e-11 1e-11"/>
            <geom type="box" size=".01 .01 .01"/></body></body></worldbody></mujoco>""")
        data = mx.SceneData(model)
        model.forward_kinematic(data)
        link = model.get_link("lever")
        frame = link.get_rotation_mat(data).astype(float)
        mass, center, tensor = rigid_group_properties([
            (3e-8, np.array([.12, .02, -.03]), np.diag([2e-11, 3e-11, 4e-11])),
            (1e-8, np.array([.09, -.01, .08]), np.eye(3) * 1e-11)])
        got = compiled_rigid_group(link, data, model.low.link_low_maps[link.index],
                                   np.asarray(model.low.link_inertias).reshape(-1, 10))
        np.testing.assert_allclose(got[0], mass, rtol=1e-6)
        np.testing.assert_allclose(got[1], frame @ center, atol=1e-7)
        np.testing.assert_allclose(got[2], frame @ tensor @ frame.T, atol=2e-16)

    def test_scene_manifest_reads_bundle_paths_and_texture_faces(self):
        import hashlib
        from mxf.benchmarks.robocasa.diagnostics.preflight import scene_asset_hashes

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "assets").mkdir()
            for name in ("mesh.obj", "face.png"):
                (folder / "assets" / name).write_bytes(name.encode())
            tree = ET.fromstring('<mujoco><compiler texturedir="assets"/><asset><mesh file="assets/mesh.obj"/>'
                                 '<texture fileleft="face.png" fileright="face.png"/></asset></mujoco>')
            self.assertEqual(scene_asset_hashes(tree, folder), {
                "assets/mesh.obj": hashlib.sha256(b"mesh.obj").hexdigest(),
                "face.png": hashlib.sha256(b"face.png").hexdigest()})

    def test_small_convex_collision_parts_still_bind_and_report_contacts(self):
        import motrixsim as mx
        from mxf.benchmarks.robocasa.motrix import preserve_convex_surfaces

        assets = Path(__file__).resolve().parents[1] / "assets/robocasa/objects"
        pieces = [("lightwheel/plant/Plant003", 7, .816551), ("objaverse/apple/apple_17", 6, .063),
                  ("lightwheel/plant/Plant003", 1, .816551), ("objaverse/lemon/lemon_16", 3, .095)]
        for folder, index, scale in pieces:
            with self.subTest(folder=folder, piece=index):
                mesh = assets / folder / "collision" / f"collision_mesh_collision_{index}.obj"
                if not mesh.is_file():
                    self.skipTest("Pinned RoboCasa collision assets are not installed")
                tree = ET.fromstring(f"""<mujoco><option gravity="0 0 0"/><asset>
                    <mesh name="part" file="{mesh}" scale="{scale} {scale} {scale}"/>
                    <mesh name="solid" vertex="-.008 -.006 -.003 .008 -.006 -.003 .007 .006 -.003 -.008 .006 -.003
                        -.008 -.006 .004 .008 -.006 .004 .007 .006 .004 -.008 .006 .004"/></asset>
                    <worldbody><geom name="collision" type="mesh" mesh="part" contype="2" conaffinity="1"/>
                    <geom name="visual" type="mesh" mesh="part" contype="0" conaffinity="0"/>
                    <body><freejoint/><geom name="probe" type="sphere" size=".003" mass=".01"/>
                    <geom name="convex" type="mesh" mesh="solid" mass=".01"/></body>
                    </worldbody></mujoco>""")
                parts = preserve_convex_surfaces(tree, assets)["collision"]
                self.assertEqual(tree.find(".//geom[@name='visual']").get("type"), "mesh")
                model = mx.load_mjcf_str(ET.tostring(tree, encoding="unicode"))
                geom = model.get_geom("collision")
                self.assertEqual((geom.mesh_name, geom.collision_group, geom.collision_affinity), ("part", 0, 0))
                indices = {model.get_geom(name).index for name in parts}
                for name in parts:
                    part = model.get_geom(name)
                    self.assertEqual((part.collision_group, part.collision_affinity), (2, 1))
                    self.assertTrue(model.low.get_collider_indices(name), name)
                model.reports.contacting_geoms = True
                vertices = np.asarray([line.split()[1:4] for line in mesh.read_text().splitlines()
                                       if line.startswith("v ")], dtype=float) * scale
                # Approach along the top support normal. A separated sphere must
                # stay clear and an overlapping sphere must excite this named geom.
                top = vertices[vertices[:, 2].argmax()]
                for height, expected in ((.005, False), (.0025, True)):
                    data = mx.SceneData(model)
                    pos = data.dof_pos.copy()
                    pos[:3] = top + [0, 0, height]
                    data.reset(model, pos, data.dof_vel, forward_kinematic=True)
                    model.step(data)
                    query = model.get_contact_query(data)
                    for probe in ("probe", "convex"):
                        touching = query.contacting_geoms(model.get_geom(probe).index)
                        self.assertEqual(bool(indices.intersection(touching)), expected, probe)
                for direction in np.vstack((np.eye(3), -np.eye(3))):
                    point = vertices[(vertices @ direction).argmax()]
                    for distance, expected in ((.004, False), (.0025, True)):
                        data = mx.SceneData(model)
                        pos = data.dof_pos.copy()
                        pos[:3] = point + direction * distance
                        data.reset(model, pos, data.dof_vel, forward_kinematic=True)
                        model.step(data)
                        touching = model.get_contact_query(data).contacting_geoms(model.get_geom("probe").index)
                        self.assertEqual(bool(indices.intersection(touching)), expected, (direction, distance))

    def test_small_convex_selection_uses_scaled_volume_and_closed_surface(self):
        from mxf.benchmarks.robocasa.collision_surfaces import preserve_convex_surfaces, tiny_convex_obj

        vertices = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\n"
        sides = "f 1 3 2\nf 1 2 4\nf 1 4 3\n"
        small = (.005, .003, .002)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "part.obj").write_text(vertices + sides + "f -3 -2 -1\n")
            tree = ET.fromstring("""<mujoco><asset>
                <mesh name="tiny" file="part.obj" scale=".005 .003 .002"/>
                <mesh name="large" file="part.obj"/></asset><worldbody>
                <geom name="active" type="mesh" mesh="tiny" contype="2" conaffinity="1"/>
                <geom name="visual" type="mesh" mesh="tiny" contype="0" conaffinity="0"/>
                <geom name="normal" type="mesh" mesh="large"/></worldbody></mujoco>""")
            parts = preserve_convex_surfaces(tree, folder)
            self.assertEqual(set(parts), {"active"})
            self.assertTrue(parts["active"])
            self.assertTrue(all(tree.find(f".//geom[@name='{name}']").get("type") == "box" for name in parts["active"]))
            # A single missing face or an inward dent invalidates the distance
            # field as a representation of MuJoCo's original convex contact hull.
            mesh = folder / "other.obj"
            mesh.write_text(vertices + sides)
            self.assertFalse(tiny_convex_obj(mesh, small))
            mesh.write_text(vertices + "v .2 .2 .2\n" + sides + "f 2 3 5\nf 3 4 5\nf 4 2 5\n")
            self.assertFalse(tiny_convex_obj(mesh, small))

    @unittest.skipUnless(find_spec("motrixsim") and version("motrixsim-core") == "0.10.1", "requires the RoboCasa MotrixSim 0.10.1 collision cooker")
    def test_microscopic_broccoli_collision_keeps_contacts_and_separate_visual_mesh(self):
        import motrixsim as mx
        from mxf.benchmarks.robocasa.collision_surfaces import MAX_BOX_ERROR_M, box_corner_error, preserve_convex_surfaces
        from mxf.geometry import rotation

        folder = Path(__file__).resolve().parents[1] / "assets/robocasa/objects/objaverse/broccoli/broccoli_1/collision"
        source = folder / "collision_mesh_collision_13.obj"
        if not source.is_file():
            self.skipTest("Pinned RoboCasa broccoli collision asset is not installed")
        vertices = np.array([line.split()[1:4] for line in source.read_text().splitlines()
                             if line.startswith("v ")], dtype=float)
        for scale in ((.092, .092, .092), (.08, .09, .10)):
            with self.subTest(scale=scale):
                tree = ET.fromstring(f"""<mujoco><option gravity="0 0 0"/><asset>
                    <mesh name="part" file="{source}" scale="{' '.join(map(str, scale))}" refquat=".5 .5 .5 .5"/>
                    </asset><worldbody><geom name="piece" type="mesh" mesh="part" contype="2" conaffinity="1"/>
                    <geom name="skin" group="1" type="mesh" mesh="part" contype="0" conaffinity="0"/>
                    <body><freejoint/><geom name="probe" type="sphere" size=".001" mass=".01"/></body></worldbody></mujoco>""")
                preserve_convex_surfaces(tree, folder)
                self.assertEqual([g.get("type") for g in tree.findall("worldbody/geom")], ["box", "mesh"])
                model = mx.load_mjcf_str(ET.tostring(tree, encoding="unicode"))
                data = mx.SceneData(model)
                model.forward_kinematic(data)
                piece = model.get_geom("piece")
                self.assertEqual((piece.collision_group, piece.collision_affinity), (2, 1))
                self.assertEqual(len(model.low.get_collider_indices("piece")), 1)
                pos = piece.get_pose(data)[:3]
                points = (vertices @ rotation(np.full(4, .5))) * scale
                np.testing.assert_allclose(pos - piece.size, points.min(axis=0), rtol=0, atol=1e-7)
                np.testing.assert_allclose(pos + piece.size, points.max(axis=0), rtol=0, atol=1e-7)
                self.assertLessEqual(box_corner_error(points, pos - piece.size, pos + piece.size), MAX_BOX_ERROR_M)
                model.reports.contacting_geoms = True
                for gap, expected in ((.0005, False), (-.0001, True)):
                    q = data.dof_pos.copy()
                    q[:3] = pos + [0, 0, piece.size[2] + .001 + gap]
                    data.reset(model, q, np.zeros_like(data.dof_vel), forward_kinematic=True)
                    model.step(data)
                    self.assertEqual(model.get_geom("probe").index in
                                     model.get_contact_query(data).contacting_geoms(piece.index), expected)

    def test_visual_obj_uses_native_first_shape_and_keeps_collision_assets(self):
        from mxf.benchmarks.robocasa.visual_meshes import bind_visual_shapes

        first = (b"v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nvt 0 0\nvn 0 0 1\n"
                 b"usemtl front\nf 1/1/1 3/1/1 2/1/1\nusemtl back\nf 1 2 4\nf 1 4 3\nf 2 3 4\n")
        attributes = b"v 2 0 0\nv 3 0 0\nv 2 1 0\nv 2 0 1\nvt 1 1\nvn 0 1 0\n"
        for boundary in (b"g proxy\n", b"o proxy\n"):
            with self.subTest(boundary=boundary), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                assets = folder / "assets"
                assets.mkdir()
                source = assets / "parts.obj"
                original = first + boundary + attributes + b"f 5 7 6\nf 5 6 8\nf 5 8 7\nf 6 7 8\n"
                source.write_bytes(original)
                (assets / "single.obj").write_bytes(b"o empty\ng visible\n" + first)
                tree = ET.fromstring("""<mujoco><compiler meshdir="assets"/><asset>
                    <mesh name="visible" file="parts.obj"/><mesh name="shared" file="parts.obj"/>
                    <mesh name="single" file="single.obj"/></asset><worldbody>
                    <geom mesh="visible" contype="0" conaffinity="0"/><geom mesh="shared"/>
                    <geom mesh="shared" contype="0" conaffinity="0"/>
                    <geom mesh="single" contype="0" conaffinity="0"/></worldbody></mujoco>""")
                bind_visual_shapes(tree, folder)
                visual, shared, single = tree.findall("asset/mesh")
                self.assertEqual((assets / visual.get("file")).read_bytes(), first + attributes)
                self.assertEqual((shared.get("file"), single.get("file")), ("parts.obj", "single.obj"))
                self.assertEqual(source.read_bytes(), original)

    def test_metric_camera_planes_reach_builder_with_projection_override_off(self):
        from unittest.mock import patch
        from mxf.benchmarks.robocasa import motrix

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "scene.xml").write_text('<mujoco><asset/><worldbody><body name="hand">'
                                              '<camera name="robot0_eye_in_hand"/></body></worldbody></mujoco>')
            for name in ("scene", "inertials"):
                (folder / (name + ".json")).write_text("{}")
            with patch.object(motrix.msd, "build", side_effect=lambda world: world):
                world = motrix.import_drawer_scene(folder, clip=(.029, 200.))
                camera, = world.hierarchy.bodies[0].link.cameras
                np.testing.assert_allclose([camera.znear, camera.zfar], [.029, 200.])
                self.assertFalse(world.visual.disable_near_clip)

    def test_wrist_draw_origin_preserves_obj_and_stl_surfaces_and_collision_sources(self):
        import struct
        from mxf.benchmarks.robocasa.visual_meshes import preserve_wrist_visibility

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            points = np.array([[.1, .2, .3], [0, 1, 0], [1, 0, 0]], dtype=np.float32)
            obj = b"".join(("v %g %g %g\n" % tuple(p)).encode() for p in points) + b"vn 0 0 1\nf 1 2 3\n"
            stl = bytes(80) + struct.pack("<I12fH", 1, 0, 0, 1, *points.flat, 15)
            (folder / "part.obj").write_bytes(obj)
            (folder / "part.stl").write_bytes(stl)
            tree = ET.fromstring("""<mujoco><visual><map znear=".001"/></visual><asset>
                <mesh name="food" file="part.obj" scale=".2 .3 .4" refquat=".5 .5 .5 .5" refpos=".1 .2 .3"/>
                <mesh name="palm" file="part.stl"/><mesh name="contact" file="part.obj"/></asset><worldbody>
                <body><freejoint/><geom mesh="food" contype="0" conaffinity="0" group="1"/>
                <geom mesh="contact" contype="0" conaffinity="0" group="1"/><geom mesh="contact"/></body>
                <body><camera name="robot0_eye_in_hand"/><geom mesh="palm" contype="0" conaffinity="0" group="1"/>
                </body></worldbody></mujoco>""")
            preserve_wrist_visibility(tree, folder, .02)
            food, palm, contact = tree.findall("asset/mesh")
            lines = (folder / food.get("file")).read_bytes().splitlines()
            self.assertEqual(lines[-2:], [b"vn 0 0 1", b"f 1 2 3"])
            stl_output = (folder / palm.get("file")).read_bytes()
            self.assertEqual((stl_output[:96], stl_output[-2:]), (stl[:96], stl[-2:]))
            for mesh, vertices, original_ref in (
                (food, np.array([line.split()[1:4] for line in lines[:3]], float), [.1, .2, .3]),
                (palm, np.frombuffer(stl_output, "<f4", count=9, offset=96).reshape(3, 3), [0, 0, 0]),
            ):
                ref = np.fromstring(mesh.get("refpos"), sep=" ")
                self.assertGreater(np.linalg.norm(ref - original_ref), 1)
                np.testing.assert_allclose(vertices - ref, points - original_ref, atol=2e-6)
            self.assertEqual(contact.attrib, {"name": "contact", "file": "part.obj"})
            self.assertEqual((folder / "part.obj").read_bytes(), obj)
            self.assertEqual((folder / "part.stl").read_bytes(), stl)

    def test_visual_only_and_unnamed_bodies_keep_compiled_inertia(self):
        from mxf.benchmarks.robocasa.motrix import apply_native_inertials

        def model():
            return ET.ElementTree(ET.fromstring('<mujoco><worldbody><body name="drawer"><body name="glass"/>'
                                                '<body><inertial mass="99"/></body></body></worldbody></mujoco>'))

        payload = [{"name": name, "parent": parent, "values": {"mass": [mass]}}
                   for name, parent, mass in (("drawer", 0, 2), ("glass", 1, 0), (None, 1, .5))]
        tree = model()
        apply_native_inertials(tree, {"schema": "native_all_bodies.v2", "bodies": payload})
        self.assertEqual([v.get("mass") for v in tree.iter("inertial")], ["2", "0", "0.5"])
        legacy = model()
        apply_native_inertials(legacy, {"drawer": {"mass": [2]}})
        self.assertEqual([v.get("mass") for v in legacy.iter("inertial")], ["2", "0", "99"])
        payload[2]["parent"] = 0
        with self.assertRaises(ValueError):
            apply_native_inertials(model(), {"schema": "native_all_bodies.v2", "bodies": payload})

    def test_reordered_collisions_keep_all_oriented_triangles_and_attributes(self):
        from mxf.benchmarks.robocasa.motrix import repair_collision_face_order

        assets = (Path(__file__).resolve().parents[1] / "upstream/robocasa" /
                  "robocasa/models/assets/objects/objaverse")
        for obj, piece in (("squash/squash_0", 2), ("apple/apple_17", 0)):
            with self.subTest(obj=obj), tempfile.TemporaryDirectory() as tmp:
                source = assets / obj / "collision" / f"collision_mesh_collision_{piece}.obj"
                if not source.is_file():
                    self.skipTest(f"Pinned RoboCasa {obj} asset is not installed")
                original = source.read_bytes()
                root = ET.Element("mujoco")
                asset = ET.SubElement(root, "asset")
                attributes = {"name": obj.split("/")[1], "refquat": "0.980785 0 0.19509 0", "scale": "0.075 0.075 0.075"}
                mesh = ET.SubElement(asset, "mesh", file=str(source), **attributes)
                repair_collision_face_order(root, Path(tmp))
                self.assertEqual({k: mesh.get(k) for k in attributes}, attributes)
                self.assertFalse(Path(mesh.get("file")).is_absolute())
                fixed = (Path(tmp) / mesh.get("file")).read_bytes().splitlines()
                lines = original.splitlines()
                self.assertEqual([v for v in lines if v.startswith(b"v ")], [v for v in fixed if v.startswith(b"v ")])
                self.assertEqual([f for f in lines if f.startswith(b"f ")][::-1], [f for f in fixed if f.startswith(b"f ")])
                self.assertEqual(source.read_bytes(), original)

    def test_toaster_latch_compares_the_same_native_post_action_phase(self):
        from copy import deepcopy
        from mxf.benchmarks.robocasa.diagnostics.door_fixtures import fractions, verify
        spec = {"opening": False, "threshold": .005, "closing_latch": .01, "joint_ranges": {"door": [0., 1.]}}
        raw = {"specification": spec, "mujoco": [], "motrixsim": []}
        for name, values in fractions(spec):
            q = values["door"]
            after = 0. if q < .01 else q
            row = {"case": name, "joint_qpos": values, "post_joint_qpos": {"door": after}, "success": after <= .005}
            raw["motrixsim"].append(deepcopy(row))
            raw["mujoco"].append({**deepcopy(row), "before_success": q <= .005, "normalized_positions": values})
        self.assertIn("outside_latch", verify(raw))
        next(r for r in raw["motrixsim"] if r["case"] == "above_threshold")["post_joint_qpos"]["door"] = .0075
        with self.assertRaisesRegex(ValueError, "post-action"):
            verify(raw)

    def test_door_boundaries_require_every_original_leaf_on_both_engines(self):
        from mxf.benchmarks.robocasa.diagnostics.door_fixtures import fractions, verify

        spec = {"opening": True, "threshold": .9, "joint_ranges": {"left": [-1., 0.], "right": [0., 1.]}}
        raw = {"specification": spec, "mujoco": [], "motrixsim": []}
        for name, f in fractions(spec):
            row = {"case": name, "joint_qpos": {"left": -f["left"], "right": f["right"]},
                   "success": all(v >= .9 for v in f.values())}
            raw["mujoco"].append({**row, "normalized_positions": f})
            raw["motrixsim"].append(row)
        self.assertIn("one_leaf_incomplete", verify(raw))
        raw["motrixsim"][-2]["success"] = True
        with self.assertRaises(ValueError):
            verify(raw)

    def test_cube_materials_require_matching_target_mesh_and_six_native_views(self):
        from mxf.benchmarks.robocasa.diagnostics.texture_probe import COLORS, FACES, admitted

        mapping = {"schema": "mxf.robocasa.materials.v1", "material_bindings": 1, "required_materials": 1,
                   "cube_shapes": ["box"], "cube_surfaces": 1, "cube_textures": ["cabinet"],
                   "mapping_sha256": "a" * 64, "differences": []}
        samples = COLORS[[0, 1, 2, 3] * 4].tolist()
        native = {"views": {k: {"pixels": samples} for k in FACES}}
        target = {"views": {k: {"pixels": samples} for k in FACES}, "backend_version": "0.10.1", "material_readback": mapping}
        certificate = {"captures": {"box": {"mujoco": native, "motrixsim": target}}, "mapping_sha256": mapping["mapping_sha256"]}
        self.assertFalse(admitted({}, "0.10.1", certificate))
        self.assertFalse(admitted(mapping, "0.10.1"))
        self.assertTrue(admitted(mapping, "0.10.1", certificate))
        target["views"]["pz"] = {"pixels": samples[::-1]}
        self.assertFalse(admitted(mapping, "0.10.1", certificate))

    def test_cube_visual_mesh_preserves_the_native_collision_primitive(self):
        import xml.etree.ElementTree as ET
        from mxf.benchmarks.robocasa.materials import prepare, readback
        from motrixsim import msd

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            Image.new("RGB", (4, 4), "red").save(folder / "cube.png")
            tree = ET.ElementTree(ET.fromstring('<mujoco><asset><texture name="grain" type="cube" file="cube.png"/>'
                '<material name="wood" texture="grain" texrepeat="3 4"/></asset><worldbody><geom name="drawer" group="1" '
                'size=".1 .2 .3" type="box" contype="2" conaffinity="4" material="wood"/></worldbody></mujoco>'))
            bindings = prepare(tree, folder)
            tree.write(folder / "target.xml")
            world = msd.from_file(folder / "target.xml")
            model = msd.build(world)
            geom = model.get_geom("drawer")
            np.testing.assert_allclose(geom.size, [.1, .2, .3])
            self.assertEqual((geom.collision_group, geom.collision_affinity), (2, 4))
            self.assertEqual(tree.find("asset/material").get("texrepeat"), "1 1")
            self.assertEqual(readback(world, model, bindings)["differences"], [])
            (folder / "cube.png").unlink()
            self.assertEqual(readback(world, model, bindings)["differences"], ["texture_binding/wood"])

    def test_kitchen_native_rule_result_is_bound_to_pre_hook_packet(self):
        import hashlib
        from mxf.evidence import kitchen_controls_readback

        state = {"arm_rad": [0.] * 7, "fingers_m": [0., 0.], "eef_m": [0.] * 3, "base_m": [0.] * 3, "torso_m": [0.]}
        action = [0.] * 12
        packet = {"action": action, "position": [1.], "velocity": [0.], "contacts": [["load", 0]]}
        fingerprint = hashlib.sha256(json.dumps(packet, sort_keys=True).encode()).hexdigest()
        left = {"action": action, "physics_ticks": 25, "mujoco": state, "max_abs_difference": dict.fromkeys(state, 0.),
                "native_rule_input": packet, "native_fixture_joints": {}, "success": False, "terminal": True}
        right = {"action": action, "physics_ticks": 25, "motrixsim": state, "source_post_actions": 1,
                 "proprioception_width": 16, "success": False, "original_success": False, "terminal": True}
        probe = {"status": "executed", "steps": [right],
                 "reference": {"initial_state_sha256": "reset", "xml_sha256": "xml", "instruction": "kitchen"},
                 "native_comparison": {"status": "executed", "reset_sha256": "reset", "xml_sha256": "xml", "steps": [left]},
                 "same_state_rule_replay": {"status": "matched", "steps": [{"action": 1, "success": False,
                                             "done": True, "fixture_joint_writes": 0, "packet_sha256": fingerprint}]}}
        record = {"reset_sha256": "reset", "xml_sha256": "xml", "instruction": "kitchen", "control_probe": probe}
        self.assertEqual(kitchen_controls_readback(record)["matched_original_rule_actions"], 1)
        packet["position"][0] = 2.
        with self.assertRaisesRegex(ValueError, "original kitchen replay"):
            kitchen_controls_readback(record)
