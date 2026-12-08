import json
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np
import importlib.util
from PIL import Image
from mxf.benchmarks.robodojo.acceptance import camera_readback, check_trace, policy_state_readback
from mxf.benchmarks.robodojo.views import CAMERAS, save_frame


class RoboDojoRegressions(unittest.TestCase):
    def test_policy_server_loads_the_checkpoint_it_verified_for_the_seed(self):
        import hashlib
        import os
        from unittest.mock import patch
        from mxf.benchmarks.robodojo import server

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            locks = root / "locks/robodojo"
            locks.mkdir(parents=True)
            specs, files = {}, []
            for seed in (0, 1):
                directory = f"weights/model-{seed}"
                specs[str(seed)] = {"path": directory, "train_config_name": f"training-{seed}"}
                for name in ("params/_METADATA", "params/manifest.ocdbt", "assets/arx_x5_sim/norm_stats.json"):
                    path = root / directory / name
                    path.parent.mkdir(exist_ok=True, parents=True)
                    data = f"released {seed}".encode()
                    path.write_bytes(data)
                    files.append({"path": str(path.relative_to(root)), "size": len(data),
                                  "sha256": hashlib.sha256(data).hexdigest()})
            (locks / "policy.json").write_text(json.dumps({"checkpoints": specs}))
            (locks / "weights.json").write_text(json.dumps(files))
            deploy = root / "XPolicyLab/policy/Pi_05/deploy.yml"
            deploy.parent.mkdir(parents=True)
            deploy.write_text("port: 0\n")
            args = SimpleNamespace(seed=0, task="stack_bowls", port=0, policy_seed=None,
                                   checkpoint=root / specs["1"]["path"])
            with patch.object(server, "run_server") as start, patch.object(server, "setup_paths"), \
                    patch.object(server, "bind_local_inputs"), patch.dict(os.environ):
                with self.assertRaisesRegex(ValueError, "training seed 0"):
                    server.serve(args, root, root)
                start.assert_not_called()
                expected = root / specs["0"]["path"]
                for selected in (None, expected):
                    args.checkpoint = selected
                    server.serve(args, root, root)
                    cfg, _ = start.call_args.args
                    self.assertEqual((cfg["model_path"], cfg["train_config_name"]), (str(expected), "training-0"))
                (expected / "params/manifest.ocdbt").write_bytes(b"changed!")
                with self.assertRaisesRegex(ValueError, "checkpoint file"):
                    server.serve(args, root, root)

    def test_solver_velocity_stops_bound_both_directions(self):
        from motrixsim import SceneData, msd
        from mxf.benchmarks.robodojo.conformance import velocity_stops
        world = msd.from_str('<mujoco><option gravity="0 0 0" timestep=".004"/><worldbody>'
                             '<body><joint name="axis" type="slide"/><geom type="box" size=".05 .05 .05" mass="1"/>'
                             '</body></worldbody><actuator><motor name="drive" joint="axis"/></actuator></mujoco>')
        world.actuators = [*world.actuators, *velocity_stops("axis", 5.)]
        model = msd.build(world)
        data = SceneData(model)
        drive = model.get_actuator("drive")
        speeds = []
        for t in range(100):
            drive.set_ctrl(data, 100. if t < 50 else -100.)
            model.step(data)
            speeds.append(float(data.dof_vel[0]))
        np.testing.assert_allclose(speeds[:12], .4 * np.arange(1, 13), atol=2e-6)
        self.assertAlmostEqual(max(speeds), 5., delta=1e-4)
        self.assertAlmostEqual(min(speeds), -5., delta=1e-4)
        self.assertAlmostEqual(float(data.dof_pos[0]), sum(speeds) * .004, delta=2e-6)

    def test_convex_cover_encloses_tiny_hull_and_bounds_the_extra_surface(self):
        from mxf.benchmarks.robodojo.convex_cover import ConvexCover, TOLERANCE
        points = np.array([[0., 0., 0.], [.008, 0., 0.], [0., .001, 0.], [0., 0., .004]])
        faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
        hull = ConvexCover(points, faces)
        boxes = hull.boxes()
        self.assertTrue(all(0 <= error <= TOLERANCE for _, _, error in boxes))
        samples = np.r_[points, np.random.default_rng(21).dirichlet(np.ones(4), 1000) @ points]
        local = (samples - hull.origin) @ hull.axes
        enclosed = np.zeros(len(samples), dtype=bool)
        for center, half, _ in boxes:
            enclosed |= np.all(np.abs(local - center) <= half + 1e-12, axis=1)
        self.assertTrue(enclosed.all())

    def test_nonplanar_physx_alarm_faces_keep_all_original_vertices(self):
        from mxf.benchmarks.robodojo.convex_cover import ConvexCover, TOLERANCE
        # organize_table, native alarm collision piece 258a5e2324ca, in metres.
        vertices = np.array([[-.028608541, -.004919624, .017091629], [-.024821378, -.004919987, .017432319],
                             [-.028608522, -.001348196, .017089104], [-.028979185, -.004926420, .008633385],
                             [-.028607550, -.002200462, .006375331], [-.025753113, -.002199329, .006374986],
                             [-.024323238, -.002194345, .013517467], [-.024319026, -.002193964, .017086731]])
        faces = [[5, 2, 7], [5, 7, 6], [0, 1, 2], [3, 1, 0], [3, 0, 2], [3, 2, 4],
                 [5, 6, 1], [5, 1, 3], [5, 3, 4], [5, 4, 2], [7, 1, 6], [7, 2, 1]]
        hull = ConvexCover(vertices, faces)
        self.assertTrue(hull.inside(hull.vertices).all())
        samples = np.random.default_rng(4).dirichlet(np.ones(len(vertices)), 512) @ hull.vertices
        samples = np.vstack([samples, hull.vertices])
        covered = np.zeros(len(samples), dtype=bool)
        boxes = hull.boxes()
        self.assertLessEqual(max(error for _, _, error in boxes), TOLERANCE)
        for center, half, _ in boxes:
            covered |= np.all(np.abs(samples - center) <= half + 1e-12, axis=1)
        self.assertTrue(covered.all())

    @unittest.skipUnless(find_spec("pxr"), "OpenUSD required")
    def test_dynamic_belt_keeps_inherited_collision_and_scene_material(self):
        from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
        from mxf.benchmarks.robodojo.surface_materials import native_surfaces

        stage = Usd.Stage.CreateInMemory()
        scene = UsdPhysics.Scene.Define(stage, "/PhysicsScene")
        material = UsdShade.Material.Define(stage, "/Materials/Default")
        properties = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        properties.CreateStaticFrictionAttr(.5)
        properties.CreateDynamicFrictionAttr(.5)
        properties.CreateRestitutionAttr(0.)
        UsdShade.MaterialBindingAPI.Apply(scene.GetPrim()).Bind(material, materialPurpose="physics")
        belt = UsdGeom.Xform.Define(stage, "/Conveyor/Belt")
        UsdPhysics.CollisionAPI.Apply(belt.GetPrim())
        UsdGeom.Mesh.Define(stage, "/Conveyor/Belt/Tread")
        UsdGeom.Mesh.Define(stage, "/Conveyor/Logo")
        surfaces = native_surfaces(stage, {}, {}, dynamic_supports=["/Conveyor"])
        self.assertEqual(surfaces["shapes"], {"/Conveyor/Belt/Tread": {
            "owner": "/Conveyor", "role": "support", "material": "/Materials/Default",
            "collision_source": "/Conveyor/Belt",
        }})
        self.assertEqual(surfaces["materials"]["/Materials/Default"]["dynamicFriction"], .5)

    @unittest.skipUnless(find_spec("motrixsim") and version("motrixsim-core") == "1.0.0", "requires the Verified MotrixSim 1.0.0 contact model")
    def test_released_contact_material_slides_and_preserves_masks(self):
        from motrixsim import SceneData, msd
        from mxf.benchmarks.robodojo.surface_materials import bind, compiled, verify

        def material(friction):
            return {"authored": True, "compliant": False, "frictionCombineMode": "average",
                    "restitutionCombineMode": "multiply", "staticFriction": friction,
                    "dynamicFriction": friction, "restitution": 0.}
        native = {"shapes": {"table": {"role": "support", "material": "wood"},
                             "foot": {"role": "object", "material": "ceramic"}},
                  "materials": {"wood": material(.8), "ceramic": material(.5)}}
        for mask, exclude, count in ((1, "", 1), (0, "", 0), (1, '<exclude body1="base" body2="load"/>', 0)):
            xml = f'''<mujoco><option timestep=".001"/><worldbody><body name="base"><geom name="table"
              type="plane" size="2 2 .1" friction=".8 0 0" contype="{mask}" conaffinity="{mask}"/></body>
              <body name="load" pos="0 0 .051"><joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 0 1"/>
              <geom type="box" name="foot" size=".05 .05 .05" mass="1" friction=".5 0 0"/></body></worldbody>
              <contact>{exclude}</contact></mujoco>'''
            world = msd.from_str(xml)
            configured = bind(world, native)
            model = msd.build(world)
            measurement = verify(native, compiled(model, configured))
            self.assertEqual(measurement["compiled_collider_pairs"].get("support", 0), count)
            data = SceneData(model)
            for _ in range(300):
                model.step(data)
            vel = data.dof_vel.copy()
            vel[0] = 2.
            data.reset(model, data.dof_pos.copy(), vel, forward_kinematic=True)
            for _ in range(100):
                model.step(data)
            self.assertAlmostEqual((2. - data.dof_vel[0]) / .981, .65 if count else 0., places=3)

        # Both fixed and driven supports must recover an initial 4 mm penetration.
        for moving, board in (([], True), (["table"], False)):
            world = msd.from_str('<mujoco><option timestep=".004"/><worldbody>'
                                 '<geom name="table" type="plane" size="2 2 .1"/>'
                                 '<body name="load" pos="0 0 .046"><joint type="slide" axis="0 0 1"/>'
                                 '<geom name="foot" type="box" size=".05 .05 .05" mass="1"/></body>'
                                 '</worldbody></mujoco>')
            bind(world, native, moving_surfaces=moving, recover_penetration=board)
            model = msd.build(world)
            data = SceneData(model)
            for _ in range(80):
                model.step(data)
            self.assertAlmostEqual(float(model.get_link("load").get_position(data)[2]), .05, delta=.0005)

    @unittest.skipUnless(find_spec("motrixsim") and version("motrixsim-core") == "1.0.0", "requires the Verified MotrixSim 1.0.0 contact model")
    def test_original_fixture_and_object_friction_without_primitive_pair_expansion(self):
        from motrixsim import SceneData, msd
        from mxf.benchmarks.robodojo.surface_materials import bind, compiled, verify
        material = {"authored": True, "compliant": False, "frictionCombineMode": "average", "restitutionCombineMode": "average",
                    "staticFriction": .42, "dynamicFriction": .42, "restitution": 0.}
        native = {"shapes": {"support": {"role": "fixture", "owner": "holder", "material": "common"},
                             "foot": {"role": "object", "owner": "cup", "material": "common"}}, "materials": {"common": material}}
        xml = ('<mujoco><option timestep=".001"/><worldbody><geom name="support" type="box" size="2 2 .01" pos="0 0 -.01"/>'
               '<body pos="0 0 .052"><joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 0 1"/>'
               '<geom name="foot" type="box" size=".05 .05 .05" mass="1"/></body></worldbody></mujoco>')
        world = msd.from_str(xml)
        bound = bind(world, native)
        model = msd.build(world)
        measured = verify(native, compiled(model, bound))
        self.assertEqual(measured["configured_pairs"], 0)
        self.assertEqual(measured["same_material_shape_pairs"], [{"shapes": ["foot", "support"], "friction": .42, "restitution": 0.}])
        data = SceneData(model)
        for _ in range(200):
            model.step(data)
        vel = data.dof_vel.copy()
        vel[0] = 2.
        data.reset(model, data.dof_pos.copy(), vel, forward_kinematic=True)
        for _ in range(100):
            model.step(data)
        self.assertAlmostEqual((2. - data.dof_vel[0]) / .981, .42, places=3)

    def test_cloth_travel_uses_native_speed_and_contact_envelope(self):
        from mxf.benchmarks.robodojo.deformable import check_cloth_travel

        initial = np.zeros((2, 3), dtype=np.float32)
        samples = {"other": {"points": initial[:1]},
                   "shirt": {"points": initial, "max_velocity_m_s": 5., "contactOffset": .008}}
        positions = np.array([[1, 0, 0], [0, 0, .207], [0, 0, 0]], dtype=np.float32)
        check_cloth_travel(samples, positions, 10, .004)
        positions[2, 2] = 1e23
        with self.assertRaisesRegex(ValueError, "shirt.*physics step 10"):
            check_cloth_travel(samples, positions, 10, .004)

    def test_welded_cloth_scoring_vertices_reproduce_native_phase_space(self):
        from mxf.benchmarks.robodojo.deformable import cloth_topology

        # The released mesh can have two render vertices for a single particle.
        original_to_solver = [0, 1, 2, 0]
        attrs = {"weldedVerticesRemapToOrig": [0, 1, 2], "weldedVerticesRemapToWeld": original_to_solver,
                 "weldedTriangleIndices": [0, 1, 2, 0, 2, 1], "springIndices": [[0, 1], [1, 2]],
                 "springRestLengths": [1., 1.], "springStiffnesses": [5000., 1e8], "springDampings": [10., 10.]}
        def attribute(name):
            value = attrs[name.split(":")[-1]]
            return SimpleNamespace(Get=lambda: value, HasAuthoredValueOpinion=lambda: True)

        prim = SimpleNamespace(GetAttribute=attribute)
        points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 0.]])
        sample = {"points": points, "rest": points.copy(), "velocity": np.zeros_like(points),
                  "triangles": np.array([[0, 1, 2], [3, 2, 1]])}
        select, expand, faces, receipt = cloth_topology(prim, sample)
        np.testing.assert_array_equal(points[select][expand], points)
        np.testing.assert_array_equal(faces, [[0, 1, 2], [0, 2, 1]])
        self.assertEqual((receipt["render_points"], receipt["simulation_points"], receipt["springs"]), (4, 3, 2))
        self.assertFalse(receipt["native_spring_network_bound"])
        sample["velocity"][3, 0] = 1
        with self.assertRaises(AssertionError):
            cloth_topology(prim, sample)
        attrs["weldedTriangleIndices"][0] = 2
        with self.assertRaisesRegex(ValueError, "triangle topology"):
            cloth_topology(prim, sample)

    def test_prestressed_cloth_substeps_use_incident_compression_and_particle_mass(self):
        from mxf.benchmarks.robodojo.cloth_springs import ClothSprings

        edges = np.array([[0, 1], [1, 2]])
        graph = ClothSprings(edges, np.ones(2), np.array([1e6, 2e6]), np.ones(2))
        rest = np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]])
        self.assertEqual(graph.substeps(rest, .03, .004), 1)
        self.assertEqual(graph.substeps(rest * .5, .03, .004), int(np.ceil(.004 * np.sqrt(3e6 / .01))))
        with self.assertRaisesRegex(ValueError, "collapsed"):
            graph.substeps(rest * 0., .03, .004)

    @unittest.skipUnless(find_spec("motrixsim") and find_spec("motrixsim.gpu"), "MotrixSim GPU SDK required")
    def test_vbd_binds_parallel_springs_with_distinct_materials_on_each_cloth(self):
        from motrixsim import msd
        from motrixsim.gpu import SceneModel
        from mxf.benchmarks.robodojo.cloth_springs import ClothSprings, bind_springs
        from mxf.benchmarks.robodojo.deformable import solver_options

        verts = np.array([[0., 0., .04], [.1, 0., .04], [.1, .1, .04], [0., .1, .04]], np.float32)
        edges = np.array([[0, 1], [1, 2], [2, 3], [3, 0], [0, 2], [1, 3], [0, 1]], np.int32)
        lengths = np.linalg.norm(verts[edges[:, 0]] - verts[edges[:, 1]], axis=1)
        rows = {}
        for i in range(2):
            graph = ClothSprings(edges, lengths, np.array([5000.] * 4 + [1e8] * 3, np.float32) * (i + 1), np.full(7, 10.))
            rows[i] = dict(category="Garment", points=verts + i, rest=verts + i, triangles=[[0, 1, 2], [0, 2, 3]],
                           mass=.04, springs=graph, Stretch=1e8, Shear=5000., Bend=5000., solverPositionIterationCount=32,
                           restOffset=.004, contactOffset=.008)
        options, _ = solver_options(rows, .001, substeps=32)
        core = msd.build(msd.from_str('<mujoco><worldbody><geom type="plane" size="1 1 .01"/></worldbody></mujoco>'))
        model = SceneModel.from_cmodel(core, build_options=options)
        bind_springs(model.low, core, options.collision, [row["springs"] for row in rows.values()])
        compiled = model.low.vbd.stretch
        self.assertEqual(compiled.term_count, 14)
        np.testing.assert_array_equal(compiled.rest_length.numpy(), np.tile(lengths, 2))
        self.assertEqual(len(model.low.vbd_contact_response_plan.entries), len(rows))

    def test_particle_score_adapter_preserves_native_object_coordinates(self):
        from mxf.benchmarks.robodojo.particles import score_predicates
        from mxf.benchmarks.robodojo.reward import LiveState

        matrix = np.array([[0., 2., 0., 0.], [-1., 0., 0., 0.], [0., 0., 1., 0.], [1., 2., 3., 1.]])
        local = np.array([[.5, 1., -2.], [2., 3., 4.]])
        world = local @ matrix[:3, :3] + matrix[3, :3]
        pose = [1., 2., 3., 1., 0., 0., 0.]
        samples = {label: {"category": kind, "after_points": 2, "instance_name": f"inst_{label}",
                   "layout_record": {"label": label}, "world_from_local": matrix,
                   "init_pos": [1., 2., 3.], "init_ori": [1., 0., 0., 0.]}
                   for label, kind in (("cloth", "Garment"), ("wine", "Fluid"))}
        state = LiveState({"robots": {}, "objects": {}, "particle_states": {"samples": samples}}, 1.)
        state.frame = {"particles": {label: {"positions_world": world.copy(), "root_pose_wxyz": pose} for label in samples}}
        scoring = matrix[:, :3].copy()
        scoring[3, 1] += .05
        state.frame["particles"]["cloth"]["score_from_local"] = scoring
        cloth = state.get_scene_object(0, state.get_instance_name(0, "cloth"))
        w, l, pos, quat = cloth.sample_mesh_vertices()
        np.testing.assert_allclose(w, world + [0., .05, 0.])
        np.testing.assert_allclose(l, local)
        np.testing.assert_allclose(np.r_[pos, quat], pose)
        wine = state.get_scene_object(0, "inst_wine")
        np.testing.assert_allclose(wine.get_particle_positions()[0], local)
        self.assertEqual(wine.init_pos, pose[:3])
        state.frame["particles"]["cloth"]["positions_world"][0, 0] = np.nan
        with self.assertRaises(ValueError):
            state.get_scene_object(0, "inst_cloth")
        rule = {"tuple": ["is_A_fluid_in_B", {"label_A": "wine"}]}
        self.assertEqual(score_predicates({"checks": [[rule, rule]], "scores": [1.]}), [rule["tuple"]])

    @unittest.skipUnless(importlib.util.find_spec("usd2msd"), "RoboDojo SDK overlay required")
    def test_inherited_usd_guide_is_hidden_and_keeps_its_contact_shape(self):
        from pxr import Usd, UsdGeom, UsdPhysics
        from motrixsim import msd
        from mxf.benchmarks.robodojo.materials import native_guide_paths
        from mxf.benchmarks.robodojo.rigid import import_layout

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "robot.usda"
            stage = Usd.Stage.CreateNew(str(path))
            arm = UsdGeom.Xform.Define(stage, "/arm")
            stage.SetDefaultPrim(arm.GetPrim())
            guides = UsdGeom.Xform.Define(stage, "/arm/collisions")
            guides.CreatePurposeAttr(UsdGeom.Tokens.guide)
            guide = UsdGeom.Cube.Define(stage, "/arm/collisions/finger")
            UsdPhysics.CollisionAPI.Apply(guide.GetPrim())
            UsdGeom.Cube.Define(stage, "/arm/visible")
            stage.GetRootLayer().Save()
            expected = str(guide.GetPath())
            self.assertEqual(native_guide_paths(stage), [expected])
            world, _, materials = import_layout(path)
            self.assertEqual(materials["guide_visibility"]["hidden_geometry"], {expected: [expected]})
            groups = {geom.name: geom.visual.group for geom in world.hierarchy.geoms}
            self.assertEqual((groups[expected], groups["/arm/visible"]), (3, 0))
            low = msd.build(world).low
            self.assertEqual(len(low.get_collider_indices(expected)), 1)

    @unittest.skipUnless(importlib.util.find_spec("usd2msd"), "RoboDojo SDK overlay required")
    def test_faces_outside_active_usd_material_subsets_inherit_parent(self):
        from pxr import Usd, UsdGeom, UsdShade
        from mxf.benchmarks.robodojo.rigid import import_layout
        from motrixsim import msd

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mesh.usda"
            stage = Usd.Stage.CreateNew(str(path))
            mesh = UsdGeom.Mesh.Define(stage, "/panel")
            mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)])
            mesh.CreateFaceVertexCountsAttr([3, 3])
            mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 2, 1, 3])
            subset = UsdGeom.Subset.Define(stage, "/panel/paint")
            subset.CreateElementTypeAttr("face")
            subset.CreateFamilyNameAttr("materialBind")
            subset.CreateIndicesAttr([0])
            for name, target in (("base", mesh), ("finish", subset)):
                material = UsdShade.Material.Define(stage, "/Looks/" + name)
                shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("Shader"))
                shader.CreateIdAttr("UsdPreviewSurface")
                material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
                UsdShade.MaterialBindingAPI.Apply(target.GetPrim()).Bind(material)
            stage.SetDefaultPrim(mesh.GetPrim())
            stage.GetRootLayer().Save()
            world, _, _ = import_layout(path)
            model = msd.build(world)
            painted = model.get_geom("/panel_paint")
            inherited = model.get_geom("/panel_mxf_unassigned_faces")
            self.assertNotEqual(painted.mesh_name, inherited.mesh_name)
            for geom in (painted, inherited):
                self.assertEqual(world.assets.meshes[geom.mesh_name].source.value["data"].triangle_count, 1)
            self.assertFalse(Usd.Stage.Open(str(path)).GetPrimAtPath("/panel/mxf_unassigned_faces"))

    @unittest.skipUnless(importlib.util.find_spec("usd2msd"), "RoboDojo SDK overlay required")
    def test_world_direction_of_conveyor_moves_only_contacting_loads(self):
        from motrixsim import msd, SceneData
        from mxf.records import write_json, file_sha256
        from mxf.benchmarks.robodojo.conveyor import MovingSurface, bind_surface

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            xml = root / "belt.xml"
            xml.write_text("""<mujoco><option timestep=".004"/><worldbody>
              <body name="belt" pos="0 0 .1" euler="0 0 90"><geom type="box" size=".6 .2 .05"/></body>
              <body name="load" pos="0 0 .17"><freejoint/><geom type="box" size=".02 .02 .02"/></body>
              <geom type="box" pos="1 0 .1" size=".2 .2 .05"/>
              <body name="stationary" pos="1 0 .17"><freejoint/><geom type="box" size=".02 .02 .02"/></body>
            </worldbody></mujoco>""")
            path = root / "native-belt-transport.json"
            write_json(path, {"task": "belt", "layout_sha256": "layout",
                              "surfaces": [{"prim": "belt", "world_m_s": [0., .1, 0.]}]})
            world = msd.from_file(xml)
            binding = bind_surface(world, root, {"task": "belt", "layout_sha256": "layout",
                                                 "conveyor_trace_sha256": file_sha256(path)})
            model = msd.build(world)
            data, surface = SceneData(model), MovingSurface(model, binding)
            for _ in range(200):
                surface.before_step(data)
                model.step(data)
            np.testing.assert_allclose(model.get_link("load").get_position(data)[:2], [0., .08], atol=.003)
            np.testing.assert_allclose(model.get_link("belt").get_position(data), [0., 0., .1], atol=.0005)
            np.testing.assert_allclose(model.get_link("stationary").get_position(data)[:2], [1., 0.], atol=.0005)

    @unittest.skipUnless(importlib.util.find_spec("pxr"), "OpenUSD required")
    def test_world_fixed_articulation_root_with_forwarded_body_targets(self):
        from pxr import Sdf, Usd, UsdGeom, UsdPhysics
        from mxf.benchmarks.robodojo.conformance import articulation_root

        stage = Usd.Stage.CreateInMemory()
        asset = UsdGeom.Xform.Define(stage, "/Holder").GetPrim()
        links = {"base": "/Holder/base", "lid": "/Holder/lid"}
        for path in links.values():
            UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Xform.Define(stage, path).GetPrim())
        internal = UsdPhysics.RevoluteJoint.Define(stage, "/Holder/hinge")
        internal.GetBody0Rel().SetTargets([links["base"]])
        internal.GetBody1Rel().SetTargets([links["lid"]])
        anchor = UsdPhysics.FixedJoint.Define(stage, "/Holder/anchor")
        link_rel = asset.CreateRelationship("baseBody")
        link_rel.SetTargets([Sdf.Path(links["base"])])
        for anchored, other in ((anchor.GetBody1Rel(), anchor.GetBody0Rel()), (anchor.GetBody0Rel(), anchor.GetBody1Rel())):
            other.SetTargets([])
            anchored.SetTargets([link_rel.GetPath()])
            self.assertEqual(articulation_root(asset, list(Usd.PrimRange(asset)), links), "base")

    @unittest.skipUnless(importlib.util.find_spec("pxr"), "OpenUSD required")
    def test_duplicate_world_anchor_keeps_distinct_and_breakable_constraints(self):
        from pxr import Gf, Usd, UsdGeom, UsdPhysics
        from mxf.benchmarks.robodojo.conformance import unique_world_anchors
        stage = Usd.Stage.CreateInMemory()
        UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Xform.Define(stage, "/A").GetPrim())
        constraints = [UsdPhysics.FixedJoint.Define(stage, "/" + name) for name in ("base", "same", "offset", "breakable")]
        for joint in constraints:
            joint.GetBody1Rel().SetTargets(["/A"])
        constraints[0].GetBreakForceAttr().Set(float(np.finfo(np.float32).max))
        constraints[2].GetLocalPos1Attr().Set(Gf.Vec3f(0., .01, 0.))
        constraints[3].GetBreakForceAttr().Set(100.)
        receipt = []
        pr = [j.GetPrim() for j in constraints]
        self.assertEqual(list(unique_world_anchors(pr, receipt)), [pr[0], pr[2], pr[3]])
        self.assertEqual(receipt, [{"retained": "/base", "duplicate": "/same", "body": "/A"}])

    @unittest.skipUnless(importlib.util.find_spec("usd2msd"), "RoboDojo SDK overlay required")
    def test_physx_convex_piece_retains_render_mass_and_separate_collision(self):
        import hashlib
        from motrixsim import msd
        from mxf.benchmarks.robodojo.collisions import bind_hulls, hull_readback
        from mxf.records import file_sha256
        xml = """<mujoco><asset><mesh name="tet" vertex="0 0 0 .02 0 0 0 .02 0 0 0 .02"/></asset>
        <worldbody><geom name="stand/collision" type="mesh" mesh="tet" pos="0 0 -.2"/>
        <body name="item"><freejoint/><inertial mass=".2" pos="0 0 0" diaginertia=".001 .001 .001"/>
        <geom name="object/collision" type="mesh" mesh="tet"/></body></worldbody></mujoco>"""
        world = msd.from_str(xml)
        vertices = np.array([[0,0,0],[.02,0,0],[0,.02,0],[0,0,.02]], dtype="<f4")
        faces = np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]], dtype="<u4")
        key = hashlib.sha256(vertices.tobytes() + faces.tobytes()).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            path = directory / "native-collision-hulls.npz"
            np.savez_compressed(path, **{key+"_v": vertices, key+"_f": faces})
            record = {"sha256": file_sha256(path), "shapes": {n: {"hulls": [key]} for n in ("object/collision", "stand/collision")}}
            target = bind_hulls(world, directory, record)
            geoms = {g.name: g for g in world.hierarchy.bodies[0].link.geoms}
            self.assertEqual(geoms["object/collision"].collision_mask.collide_group, 0)
            self.assertNotEqual(geoms["object/collision/physx_hull_0"].collision_mask.collide_group, 0)
            self.assertEqual(geoms["object/collision/physx_hull_0"].visual.group, 3)
            model = msd.build(world)
            self.assertAlmostEqual(model.get_link("item").mass, .2, places=6)
            for name in ("object/collision", "stand/collision"):
                self.assertEqual(len(model.low.get_collider_indices(name + "/physx_hull_0")), 1)
            self.assertEqual(hull_readback(directory, {"native_collision_hulls": record},
                                          {"native_collision_hulls": target})["compiled_hulls"], 2)

    def test_tic_tac_toe_original_distinct_cell_callback_and_closure(self):
        import sys
        from unittest.mock import patch
        from mxf.benchmarks.robodojo.reward import decode_rule, encode_rule, task_mixin
        source = Path(__file__).resolve().parents[1] / "upstream/robodojo"
        if not (source / "task/RoboDojo/tasks/play_tic_tac_toe.py").is_file():
            self.skipTest("Verified task source required")
        # This unit fixture supplies cell membership below. Only the task
        # constructor imports the heavy Isaac reward manager.
        with (patch.object(sys, "path", [str(source.resolve()), *sys.path]),
              patch.dict(sys.modules, {"env.reward_manager.reward_manager": SimpleNamespace(RewardManager=object)})):
            mixin = task_mixin("play_tic_tac_toe", "PlayTicTacToeCommon")
        env = object.__new__(mixin)
        cells = {"player_piece0": {0}, "player_piece1": {0, 1}, "opponent_piece0": {2}}
        parser = SimpleNamespace(env=env, is_A_point_above_B_point_by_z_range=lambda args: True,
            is_A_xy_close_to_B_support_point=lambda args: int(args["B_tag"].split("/")[1]) in cells.get(args["label_A"], ()))
        env.reward_manager = SimpleNamespace(func_parser=parser)
        state = SimpleNamespace(task="play_tic_tac_toe", reward_manager=env.reward_manager, scene_manager=None)
        full, two = [encode_rule(f, parser) for f in (env._all_board_cells_distinct, env._at_least_distinct_player_cells(2))]
        self.assertEqual(two["factory_count"], 2)
        for added_opponent_cell in (False, True):
            if added_opponent_cell:
                cells["opponent_piece1"] = {1}
            for orig, spec in ((env._all_board_cells_distinct, full), (env._at_least_distinct_player_cells(2), two)):
                self.assertEqual(orig(0), decode_rule(spec, SimpleNamespace(env=state))(0))
            self.assertEqual(decode_rule(two, SimpleNamespace(env=state))(0), float(not added_opponent_cell))
        with self.assertRaises(ValueError):
            decode_rule({**two, "source_sha256": "incorrect"}, SimpleNamespace(env=state))

    def test_support_finger_accepts_preload_outside_physical_travel(self):
        from motrixsim import SceneData, msd
        from mxf.benchmarks.robodojo.conformance import bind_robot_drives
        from mxf.benchmarks.robodojo.gripper import SupportGripper

        xml = ('<mujoco><option gravity="0 0 0"/><worldbody><body name="/panda/pad">'
               '<joint name="finger" type="slide" range="0 .04"/>'
               '<geom type="box" size=".01 .01 .02" mass=".022"/></body></worldbody>'
               '<actuator><position name="finger_actuator" joint="finger" kp="1" ctrlrange="0 .04"/>'
               '</actuator></mujoco>')
        robot = {"type": "support", "prim_path": "/panda", "gripper_finger_links": ["pad"],
                 "joint_position": [.02], "joint_velocity": [0.], "joint_target": [.02],
                 "joint_names": ["finger"], "joint_paths": {"finger": "finger"},
                 "arm_indices": [], "gripper_indices": [0], "drive_properties": {
                     "kp": [2000.], "kd": [100.], "limits": [[0., .04]], "max_force": [200.], "max_velocity": [.2]}}
        world = msd.from_str(xml)
        ref = {"robots": {"support_arm0": robot}, "dt": .004,
               "support_queue": {"initial_commands": {"gripper": {"velocity": [.02]}}}}
        bind_robot_drives(world, ref, effort_fingers={"finger"})
        model = msd.build(world)
        motor = model.get_actuator("finger_actuator")
        self.assertIsNone(motor.ctrl_range)
        self.assertEqual(motor.typ, "motor")
        np.testing.assert_allclose(np.ravel(model.get_joint("finger").range), [0., .04])
        np.testing.assert_allclose(np.ravel(motor.force_range), [-200., 200.])
        gripper, data = SupportGripper(model, ref, "support_arm0"), SceneData(model)
        data.reset(model, np.array([.02], dtype=np.float32), np.zeros(1, dtype=np.float32))
        for target in (-.01, -1., .03):
            gripper.target[:] = target
            gripper.step(model, data)
            trace = gripper.trace(data)
            expected = 2000 * (target - trace["position"]) + 100 * (.02 - trace["velocity"])
            np.testing.assert_allclose(trace["force_n"], np.clip(expected, -200, 200), atol=1e-5)
            self.assertLessEqual(abs(data.dof_vel.item()), .200001)
            self.assertAlmostEqual(gripper.substeps * model.options.timestep, .004)

    def test_compiled_hull_distance_accounts_for_diagonal_corner_error(self):
        from mxf.benchmarks.robodojo.collisions import convex_overhang
        from mxf.benchmarks.robodojo.convex_cover import CORNERS
        self.assertEqual(convex_overhang(CORNERS, CORNERS, np.eye(3)), 0.)
        self.assertAlmostEqual(convex_overhang(np.full((1, 3), 1.0003), CORNERS, np.eye(3)),
                               np.sqrt(3.) * .0003)

    def test_convex_extension_rejects_a_gap_between_disjoint_solids(self):
        from mxf.benchmarks.robodojo.convex_extension import certified, expanded_membership
        points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
        faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
        def tetra(v):
            a, b, c = v[faces].transpose(1, 0, 2)
            normals = np.cross(b - a, c - a)
            normals /= np.linalg.norm(normals, axis=1, keepdims=True)
            return SimpleNamespace(points=v, simplices=faces, equations=np.c_[normals, -(a * normals).sum(1)])
        _, membership = expanded_membership([tetra(points), tetra(points + [3, 0, 0])], .0005)
        self.assertTrue(certified(points + [.0001, 0, 0], faces, membership))
        bridged = points.copy()
        bridged[1, 0] += 3.
        self.assertFalse(certified(bridged, faces, membership))

    def test_prequeued_support_drive_starts_on_first_tick_and_couples_velocity_with_position(self):
        from mxf.benchmarks.robodojo.support import SupportTrajectory
        from mxf.benchmarks.robodojo.acceptance import support_control_readback
        from mxf.records import file_sha256, write_array, write_json
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            q, v, g = np.array([[.1, -.2], [.3, -.4]]), np.array([[.4, .8], [-.2, .3]]), np.array([[.8, .74], [.7, .68]])
            path = folder / "support-initial-queue.npz"
            np.savez_compressed(path, arm_position=q, arm_velocity=v, gripper_position=g, gripper_velocity=g*0)
            robot = {"type": "support", "arm_indices": [0, 1], "gripper_indices": [2, 3], "gripper_scale": [0., 1.],
                     "gripper_mimic": [1., 0.], "drive_properties": {"kp": [10.]*4, "kd": [2.]*4}}
            receipt = {"schema": "mxf.robodojo.support-queue.v1", "task": "make_kong", "eval_seed": 1, "original_env_seed": 3,
                "layout_sha256": "sealed", "arm": "panda", "ticks": 2, "widths": {"arm": 2, "gripper": 2}, "sha256": file_sha256(path),
                "control_keys": {"arm": "left_arm_joint_state", "gripper": "left_ee_joint_state"},
                "queries_before": 0, "queries_after": 1, "initial_commands": {role: {"position": [0., 0.], "velocity": [0., 0.]}
                                                                             for role in ("arm", "gripper")}}
            native = {"task": "make_kong", "seed": 1, "layout": 3, "layout_sha256": "sealed", "robots": {"panda": robot},
                      "support_queue": receipt, "dt": .05, "control_hz": 10}
            targets = np.zeros(4)
            c = SimpleNamespace(targets={"panda": targets}, read_joints=lambda side: np.zeros(4), data=None)
            t = SupportTrajectory(c, native, folder)
            c.actuators = {"panda": [SimpleNamespace(get_ctrl=lambda data, i=i: np.array(t.effective[i])) for i in range(4)]}
            rows, original = [], []
            self.assertTrue(t.queried)
            for i in range(5):
                t.tick()
                rows.append({"step": i+1, "joint_targets": {"panda": targets.copy()}, "support": t.trace()})
                if i < len(q):
                    original.append({"tick": i+1, "support_command": True, "measured_primary_before": 0.,
                        "position": targets.copy(), "velocity": list(v[i]) + [0., 0.]})
            np.testing.assert_allclose(rows[0]["support"]["drive_commands"], [.18, -.04, .2, .2])
            self.assertEqual([r["support"]["consumed"] for r in rows], [1, 2, 2, 2, 2])
            raw = folder / "support-native-prefix.json"
            write_json(raw, {"task": "make_kong", "layout_sha256": "sealed", "queue_sha256": receipt["sha256"],
                             "physics_ticks_per_action": 2, "first_command_tick": 1, "steps": original,
                             "mode": "complete_support_trajectory", "original_stability": {"checked": True, "candidate_unstable": False}})
            write_json(folder / "result.json", {"first_support_command_tick": 1})
            native["support_prefix_sha256"] = file_sha256(raw)
            for tamper in (False, True):
                if tamper:
                    rows[0]["support"]["drive_commands"][1] += .05
                with write_array(folder / "steps.json") as append:
                    for row in rows:
                        append(row)
                if tamper:
                    with self.assertRaises(ValueError):
                        support_control_readback(folder, folder, native, 5)
                else:
                    self.assertEqual(support_control_readback(folder, folder, native, 5)["native_drive_ticks"], 2)
            archived = json.loads(raw.read_bytes())
            del archived["first_command_tick"]
            pending = [{"tick": tick, "support_command": False, "measured_primary_before": 0.,
                        "position": [0.] * 4, "velocity": [0.] * 4} for tick in (1, 2)]
            archived["steps"] = pending + [{**row, "tick": row["tick"] + 2} for row in archived["steps"]]
            write_json(raw, archived)
            native["support_prefix_sha256"] = file_sha256(raw)
            with self.assertRaisesRegex(ValueError, "different physics ticks"):
                support_control_readback(folder, folder, native, 5)
            receipt["control_keys"]["gripper"] = "support_ee0_joint_state"
            t = SupportTrajectory(c, native, folder)
            t.queried = True
            t.tick()
            np.testing.assert_allclose(c.targets["panda"][2:], [.8, .74])

    def test_dojo_articulated_joint_limits_and_link_frames(self):
        from mxf.benchmarks.robodojo.conformance import compare_articulations

        native = {"objects": {"cover": {"category": "Articulation",
                   "articulation_joints": {"hinge": {"position": .1, "velocity": -.2, "lower": -.3, "upper": .8}},
                   "native_link_poses_wxyz": {"lid": [1., 2., 3., 1., 0., 0., 0.]}}}}
        actual = {"joints": {"hinge": {"position": .1, "velocity": -.2, "limits": [-.3, .8]}},
                  "links_wxyz": {"lid": [1., 2., 3., -1., 0., 0., 0.]}}
        target = {"articulated_objects": {"cover": actual}}
        self.assertEqual(compare_articulations(native, target)["differences"], [])
        actual["joints"]["hinge"]["limits"][1] = None
        actual["links_wxyz"]["lid"][2] += .001
        self.assertEqual(compare_articulations(native, target)["differences"],
                         ["articulation_link_frame/cover/lid", "articulation_upper/cover/hinge"])

    @unittest.skipUnless(importlib.util.find_spec("usd2msd") and importlib.util.find_spec("pxr"), "USD engine overlay required")
    def test_dojo_object_checks_uv_assignment_per_oriented_corner(self):
        from mxf.benchmarks.robodojo.assets import compile_asset, source_uv_fingerprint
        from pxr import Sdf, Usd, UsdGeom

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "square.usda"
            stage = Usd.Stage.CreateNew(str(path))
            mesh = UsdGeom.Mesh.Define(stage, "/Square")
            stage.SetDefaultPrim(mesh.GetPrim())
            points = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]], dtype=np.float32)
            mesh.CreatePointsAttr(points)
            mesh.CreateFaceVertexCountsAttr([3, 3])
            mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 2, 3])
            uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying")
            uv.Set([(0, 0), (1, 0), (1, 1), (0, 1)])
            uv.SetIndices([0, 1, 2, 0, 2, 3])
            stage.GetRootLayer().Save()
            a = source_uv_fingerprint(mesh, points)
            observed = compile_asset(path, root)
            self.assertEqual(observed["mesh_differences"], [])
            self.assertEqual(observed["matching_triangle_uv_meshes"], 1)
            uv.SetIndices([1, 0, 2, 0, 2, 3])
            self.assertNotEqual(a, source_uv_fingerprint(mesh, points))

    def test_placement_requires_two_fingers_of_one_arm_in_one_tick_and_physical_impulse(self):
        from mxf.benchmarks.robodojo.contacts import PlacementMonitor
        from mxf.benchmarks.robodojo.acceptance import placement_readback
        from mxf.records import write_array

        other = {"a": ("left", "pad1"), "b": ("left", "pad2"), "c": ("right", "pad2"), "s": "mat"}
        specs = {name: ("mouse", label) for name, label in other.items()}
        settings = {"supports": {"mouse": "mat"}, "min_impulse_ns": 1e-5, "origin": [1, 2, 3],
                    "actors": [{"robot": r, "finger": f} for r, f in list(other.values())[:3]]}
        native = {"placement_monitor": settings, "dt": .005}
        packets = {}
        def packet(name, data):
            value = np.zeros(1 + 6 * PlacementMonitor.MAX_POINTS)
            if name in packets:
                value[:7] = [1., 0., packets[name], 0., 1.25, 2.5, 3.75]
            return value
        monitor = PlacementMonitor(SimpleNamespace(get_sensor_value=packet), None, native, specs)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            states = []
            with write_array(root / "steps.json") as append:
                for tick, packets in enumerate(({"a": .01, "c": .01, "s": .001}, {"b": .01, "s": .01},
                                                {"a": .01, "b": .01}, {}, {}, {}), 1):
                    if tick % 2:
                        monitor.begin_action()
                    append({"step": tick, "placement_contacts": monitor.after_step()})
                    if not tick % 2:
                        states.append({"placement": monitor.frame()})
            self.assertEqual(states[0]["placement"], {"held": [], "support_points": {"mouse": [[.25, .5, .75]]}})
            self.assertEqual([s["placement"]["held"] for s in states], [[], ["mouse"], []])
            readback = placement_readback(root, native, states, 2)
            self.assertEqual((readback["windows_with_pinch"], readback["windows_with_support"]), (1, 1))
            states[0]["placement"]["held"].append("mouse")
            with self.assertRaises(ValueError):
                placement_readback(root, native, states, 2)

    @unittest.skipUnless(importlib.util.find_spec("usd2msd") and importlib.util.find_spec("pxr"), "USD engine overlay required")
    def test_dojo_gltf_preserves_base_color_and_connected_texture(self):
        from pxr import Usd
        from mxf.benchmarks.robodojo.acceptance import material_readback
        from mxf.benchmarks.robodojo.materials import source_colors
        from mxf.benchmarks.robodojo.rigid import import_layout

        with tempfile.TemporaryDirectory() as directory:
            stage = Path(directory) / "color.usda"
            Image.new("RGB", (2, 2), (40, 80, 120)).save(stage.with_name("color.png"))
            stage.write_text('''#usda 1.0
def Xform "World"
{
    def Cube "Object" (prepend apiSchemas = ["MaterialBindingAPI"])
    {
        rel material:binding = </World/Paint>
    }
    def Material "Paint"
    {
        token outputs:mdl:surface.connect = </World/Paint/Shader.outputs:out>
        def Shader "Shader"
        {
            uniform token info:mdl:sourceAsset:subIdentifier = "gltf_material"
            color3f inputs:base_color_factor = (0.25, 0.7, 0.01)
            token inputs:base_color_texture.connect = </World/Paint/Lookup.outputs:out>
            token outputs:out
        }
        def Shader "Lookup"
        {
            asset inputs:texture = @color.png@
            token outputs:out
        }
    }
}''')
            world, _, recorded = import_layout(stage)
            original = {"gltf_linear_colors": source_colors(Usd.Stage.Open(str(stage)))}
            checked = material_readback(original, {"gltf_materials": recorded})
            self.assertEqual((checked["source_materials"], checked["checked_texture_bindings"]), (1, 1))
            material, = recorded["materials"].values()
            self.assertTrue(np.allclose(material["imported_linear_rgba"], [.25, .7, .01, 1.]))
            texture, = world.assets.textures.values()
            self.assertEqual(Path(texture.source.value), stage.with_name("color.png"))
            material["imported_linear_rgba"] = [.5, .5, .5, 1.]
            with self.assertRaisesRegex(ValueError, "base color"):
                material_readback(original, {"gltf_materials": recorded})

    def test_dojo_point_contacts_keep_force_onset_velocity_and_previous_tick(self):
        from motrixsim import SceneData, msd
        from mxf.benchmarks.robodojo.contacts import ImpactMonitor, add_contact_sensors
        from mxf.benchmarks.robodojo.reward import LiveState

        world = msd.from_str('<mujoco><worldbody><body name="pad"><geom type="box" size=".2 .2 .01"/></body>'
                             '<body name="ball" pos="0 0 .12"><freejoint name="ball"/>'
                             '<geom type="sphere" size=".02" mass=".5"/></body></worldbody></mujoco>')
        ref = {"env_origin": [0, 0, 0], "robots": {}, "contact_velocity_labels": ["ball"],
               "contact_pairs": [["ball", "pad"]], "contact_monitor_settings": {"max_samples": 8, "max_contact_count": 16},
               "objects": {"ball": {"prim_path": "ball", "rigid_state": {"com": [0, 0, 0]}}, "pad": {"prim_path": "pad"}}}
        sensors = add_contact_sensors(world, ref)
        model = msd.build(world)
        data = SceneData(model)
        monitor = ImpactMonitor(model, data, ref, sensors)
        first = None
        for _ in range(500):
            state = monitor.before_step()
            model.step(data)
            events = monitor.after_step(state)
            if events and first is None:
                first = events[0]
        self.assertIsNotNone(first)
        self.assertEqual(first["prev_forces"], [])
        self.assertLess(first["states"]["ball"]["lin"][2], -.3)
        self.assertGreater(max(first["forces"]), 2.)
        history = monitor.frame()
        self.assertEqual(len(history), 8)
        self.assertAlmostEqual(history[-1]["forces"][0], .5 * 9.81, places=2)
        self.assertEqual(history[-1]["prev_positions"], history[-2]["positions"])
        view = LiveState(ref, [])
        view.frame = {"impact_samples": history}
        self.assertEqual(view.get_contact_samples(0, "pad", "ball", after_step=498, upto_step=499), [history[-2]])

    def test_dojo_clutter_preserves_native_names_without_becoming_a_task_label(self):
        from mxf.benchmarks.robodojo.reward import LiveState
        objects = {key: {"category": category, "instance_name": name,
                         "layout_record": {"inst_name": name, **({"label": label} if label else {})}}
                   for key, category, name, label in (("cupA", "Geometry", "geom0", "cupA"),
                       ("cupB", "Rigid", "rigid0", "cupB"), ("cup_clutter", "Rigid", "cup_clutter", None))}
        state = LiveState({"objects": objects, "robots": {}}, [])
        self.assertEqual(state.get_labels_by_prefix(0, "cup"), ["cupB", "cupA"])
        self.assertIsNone(state.get_instance_name(0, "cup_clutter"))
        self.assertEqual(state.get_instance_name(0, "cupA"), "geom0")
        self.assertEqual(state.get_layout_records(0, "Rigid")[-1], {"inst_name": "cup_clutter"})

    def test_dojo_motion_probes_use_named_joint_indices_for_the_policy(self):
        from mxf.benchmarks.robodojo.policy import ARMS, JointActions
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            robot = root / "Assets/Robots/x5"
            robot.mkdir(parents=True)
            (robot / "robot_config.yml").write_text("gripper_scale: [0, 1]\ngripper_move: {sign: 1, mimic: [follower, 1, 0]}\n")
            arms, fingers = [1, 2, 3, 4, 5, 6], [0, 7]
            native = {"robots": {side: {"arm_indices": arms, "gripper_indices": fingers} for side in ARMS},
                      "dt": .01, "control_hz": 50, "last_commanded_gripper": dict.fromkeys(ARMS, .5)}
            targets = {side: np.zeros(8) for side in ARMS}
            measured = {side: np.zeros(8) for side in ARMS}
            def tick():
                for side in ARMS:
                    measured[side][:] = targets[side]
            controller = SimpleNamespace(targets=targets, read_joints=lambda s: measured[s].copy(), tick=tick)
            protocol = JointActions(controller, native, root)
            action = np.r_[.1 * np.arange(6), .7, -.1 * np.arange(6), .35]
            protocol.apply(action)
            np.testing.assert_allclose(targets["left_arm"][arms], action[:6])
            np.testing.assert_allclose(targets["right_arm"][arms], action[7:13])
            self.assertEqual(targets["left_arm"][0], targets["left_arm"][7])
            np.testing.assert_allclose(protocol.state()[:6], action[:6])

    def test_dojo_compares_live_drive_target_and_welded_tensor_to_physx(self):
        from mxf.benchmarks.robodojo.conformance import compare_mechanics
        spec = {"prim_path": "/robot", "joint_names": ["hinge"], "joint_position": [.2],
                "joint_velocity": [0.], "joint_target": [.4],
                "drive_properties": {"limits": [[-1., 1.]], "kp": [100.], "kd": [2.], "max_force": [25.]}}
        inertial = {"mass": .1, "com": [0., .01, 0.], "inertia": np.diag([.01, .02, .03])}
        native = {"objects": {"cube": {"category": "Rigid", "rigid_state": inertial}}, "robots": {"left_arm": spec}}
        joint = {"target": "/robot/joints/hinge", "kp": 100., "kd": 2., "limits": [-1., 1.],
                 "force_range": [-25., 25.], "position": .2, "velocity": 0., "command": .4}
        target = {"robot_drives": {"left_arm": {"hinge": joint}},
                  "welded_inertials": {"cube": {**inertial, "fixed_group_links": 2}}}
        self.assertEqual(compare_mechanics(native, target)["differences"], [])
        joint.update(command=.2, kd=1., force_range=[None, None])
        target["welded_inertials"]["cube"]["inertia"] = np.diag([.01, .02, .04])
        self.assertEqual(compare_mechanics(native, target)["differences"],
                         ["command/left_arm/hinge", "force_limit/left_arm/hinge", "inertia_kg_m2/cube", "kd/left_arm/hinge"])

    def test_dojo_uses_the_actual_render_product_projection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pixels = np.arange(96, dtype=np.uint8).reshape(4, 8, 3)
            source, target = {}, {}
            projection = [[2, 0, 0, 0], [0, 4, 0, 0], [0, 0, 0, -1], [0, 0, .01, 0]]
            for name in CAMERAS:
                frame = save_frame(pixels, root, name)
                source[name] = {**frame, "world_pose_wxyz": [0, 0, 0, 1, 0, 0, 0],
                                "render_projection": projection, "sensor_intrinsic_cv": [[8, 0, 4], [0, 10, 2], [0, 0, 1]]}
                target[name] = {**frame, "motrixsim_fovy_deg": np.rad2deg(2 * np.arctan(.25)),
                                "motrixsim_world_pose_xyzw": [0, 0, 0, 0, 0, 0, 1]}
            native = {"reset_observation": {"cameras": source}}
            self.assertLess(camera_readback(root, root, native, target)["cam_head"]["intrinsic_error_px"], 1e-10)
            Image.fromarray(np.zeros_like(pixels)).save(root / "cam_head.png")
            with self.assertRaisesRegex(ValueError, "Invalid pixels"):
                camera_readback(root, root, native, target)

    @unittest.skipUnless(find_spec("pxr"), "requires the RoboDojo USD runtime")
    @unittest.skipUnless(find_spec("usd2msd"), "RoboDojo SDK overlay required")
    def test_imported_wrist_cameras_follow_the_usd_mounts(self):
        from motrixsim import SceneData, msd
        from pxr import Gf, Usd, UsdGeom, UsdRender
        from mxf.benchmarks.robodojo.views import import_cameras

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cameras.usda"
            stage = Usd.Stage.CreateNew(str(path))
            for name, parent in zip(CAMERAS, ("/head", "/left", "/right"), strict=True):
                sensor = UsdGeom.Camera.Define(stage, parent + "/device/" + name)
                sensor.AddTranslateOp().Set((.1, 0., 0.))
                product = UsdRender.Product.Define(stage, "/products/" + name)
                product.CreateCameraRel().SetTargets([sensor.GetPath()])
                product.CreateResolutionAttr().Set(Gf.Vec2i(64, 48))
            stage.GetRootLayer().Save()
            body = '<body name="/{}"><joint type="hinge" axis="0 0 1"/><geom type="box" size=".05 .02 .02"/></body>'
            world = msd.from_str('<mujoco><worldbody>' + body.format('left') + body.format('right') + '</worldbody></mujoco>')
            import_cameras(world, path)
        model = msd.build(world)
        data = SceneData(model)
        data.reset(model, [.5, -.6], [0., 0.], forward_kinematic=True)
        poses = {cam.name: cam.get_pose(data) for cam in model.cameras}
        for name, angle in zip(CAMERAS, (0., .5, -.6), strict=True):
            np.testing.assert_allclose(poses[name][:3], [.1 * np.cos(angle), .1 * np.sin(angle), 0.], atol=1e-6)
            self.assertAlmostEqual(abs(float(poses[name][3:] @ [0., 0., np.sin(angle/2), np.cos(angle/2)])), 1., places=6)

    def test_dojo_forward_uses_physical_arm_joints_and_committed_gripper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            robot = root / "Assets/Robots/x5"
            robot.mkdir(parents=True)
            (robot / "robot_config.yml").write_text("gripper_scale: [0, 1]\ngripper_move: {sign: 1}\n")
            sides = ("left_arm", "right_arm")
            native = {"dt": 1, "control_hz": 1, "instruction": "align",
                      "robots": {s: {"arm_indices": list(range(6)), "gripper_indices": [6, 7]} for s in sides},
                      "reset_observation": {"instruction": "align", "state": {
                          **{s + "_joint_state": [0] * 6 for s in sides},
                          **{s + "_ee_joint_state": [0] for s in ("left", "right")}}}}
            step = {"step": 1, "joint_position": {s: [.1] * 8 for s in sides},
                    "joint_targets": {s: [.8] * 8 for s in sides}}
            (root / "steps.json").write_text(json.dumps([step]))
            for measured in (.1, .8):
                frames = [{"type": "forward", "control_step": 0, "images": {}, "state": [0] * 14},
                          {"type": "forward", "control_step": 1, "state": ([measured] * 6 + [.8]) * 2}]
                (root / "policy-steps.jsonl").write_text("\n".join(map(json.dumps, frames)))
                if measured == .1:
                    self.assertEqual(policy_state_readback(root, native, root)["max_state_error"], 0.)
                else:
                    with self.assertRaisesRegex(ValueError, "measured robot state"):
                        policy_state_readback(root, native, root)

    def test_released_policy_chunks_preserve_rng_across_resets(self):
        from mxf.benchmarks.robodojo.rng import read_keys

        rows = [{"index": 1, "seed": 2, "before": [0, 2], "after": [55, 19], "actions": [50, 14], "actions_sha256": "a" * 64},
                {"index": 2, "seed": 2, "before": [55, 19], "after": [61, 28], "actions": [50, 14], "actions_sha256": "b" * 64}]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "policy-rng.jsonl"
            for earlier, width, valid in (([55, 19], 14, True), ([0, 2], 14, False), ([55, 19], 7, False)):
                rows[1].update(before=earlier, actions=[50, width])
                path.write_text("\n".join(map(json.dumps, rows)))
                if valid:
                    self.assertEqual(read_keys(path, 2), rows)
                else:
                    with self.assertRaises(ValueError):
                        read_keys(path, 2)

    def test_dojo_terminal_trace_must_use_real_control_to_physics_ratio(self):
        fwd = {"type": "forward", "forward": 1, "control_step": 0, "state": [0] * 14,
               "images": {k: "a" * 64 for k in ("cam_head", "cam_left_wrist", "cam_right_wrist")},
               "action_chunk_sha256": "b" * 64}
        act = {"type": "action", "action": [0] * 14, "control_step": 1, "physics_step": 10,
               "task_failed": True, "success": False, "episode_score": 0, "progress_score": 0}
        result = {**act, "policy_action_count": 1, "policy_forwards": 1}
        native = {"dt": .004, "control_hz": 25}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "steps.jsonl"
            for ticks in (10, 9):
                path.write_text(json.dumps(fwd) + "\n" + json.dumps({**act, "physics_step": ticks}) + "\n")
                if ticks == 10:
                    self.assertEqual(check_trace(path, result, native)["physics_ticks"], ticks)
                else:
                    with self.assertRaises(ValueError):
                        check_trace(path, result, native)
