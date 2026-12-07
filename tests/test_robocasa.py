import json
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image


class RoboCasaRegressions(unittest.TestCase):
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
