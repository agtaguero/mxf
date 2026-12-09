from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.parse import unquote
import xml.etree.ElementTree as ET

import numpy as np
from mxf.benchmarks.libero.assets import SceneDefinition, place_fixtures
from mxf.benchmarks.libero.comparison import compare
from mxf.benchmarks.libero.diagnostics.audit import audit_episode, report_text
from mxf.benchmarks.libero.diagnostics.reference_evidence import verify
from mxf.benchmarks.libero.diagnostics.stove_burner_audit import scene_signature
from mxf.benchmarks.libero.evaluation import episode_process, fixture_sha256, reset_state_sha256, run_motrix, write_json
from mxf.benchmarks.libero.native import native_config
from mxf.benchmarks.libero.policy import policy_worker
from mxf.benchmarks.libero.policy_worker import create_policy
from mxf.paths import ROOT
from mxf.resources import digest, read_lock


def recorded_run(folder, engine):
    case = folder / "task-00/state-00"
    case.mkdir(parents=True)
    write_json(folder / "run.json", {
        "engine": engine, "engine_version": "1", "mode": "closed_loop", "suite": "libero_spatial",
        "tasks": [0], "episodes": 1, "max_steps": 220, "environment_seed": 0, "policy_seed": 7,
        "weights_sha256": "weights", "model_manifest_sha256": "manifest",
    })
    write_json(folder / "policy.json", {"instructions": {"0": "move the bowl"}})
    write_json(case / "result.json", {"scene_sha256": "a" * 64, "scene_assets_sha256": digest({}),
                                      "initial_state_sha256": "state", "fixtures_sha256": "fixtures",
                                      "reset_state_sha256": reset_state_sha256({"hinge": {"qpos": [.2], "qvel": [0.]}}, {}),
                                      "steps": 220, "termination": "horizon", "success": False})
    return case


class LiberoRegressions(unittest.TestCase):
    def test_trace_audit_accepts_native_state_precision_and_unclipped_actions(self):
        from mxf.benchmarks.libero.evaluation import rollout
        from mxf.benchmarks.libero.observations import RGB_FIELDS, STATE_FIELDS

        obs = {k: np.zeros((256, 256, 3), np.uint8) for k in RGB_FIELDS}
        obs.update({k: np.ones(width, dtype=np.float64) for k, width in STATE_FIELDS.items()})
        obs["robot0_gripper_qpos"] = obs["robot0_gripper_qpos"].astype(np.float32)
        env = SimpleNamespace(step=lambda action: (obs, 0., False, {}))
        policy = SimpleNamespace(call=lambda *args: [0, 0, 0, 0, 0, 0, 1.2])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            case = root / "task-00/state-00"
            case.mkdir(parents=True)
            result = rollout(env, policy, obs, 1, case, video=True)
            ids = {"initial_state_sha256": "a" * 64, "fixtures_sha256": fixture_sha256({}),
                   "reset_state_sha256": reset_state_sha256({}, None)}
            write_json(case / "initial-state.json", {**ids, "fixtures": {}, "joints": {}})
            write_json(case / "result.json", {**result, **ids})
            self.assertEqual(audit_episode(root, 0, 0, root, 1, None)["frames"], 1)
            with np.load(case / "policy-inputs.npz") as inputs:
                invalid = dict(inputs)
            invalid["robot0_eef_pos"] = invalid["robot0_eef_pos"].astype(np.int64)
            np.savez(case / "policy-inputs.npz", **invalid)
            with self.assertRaisesRegex(ValueError, "invalid model input"):
                audit_episode(root, 0, 0, root, 1, None)

    def test_scene_identity_covers_referenced_assets_and_freezes_imported_bytes(self):
        from mxf.benchmarks.libero.assets import prepare_scene
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "native"
            assets = folder / "assets"
            assets.mkdir(parents=True)
            xml = '<mujoco><asset><mesh file="assets/finger.stl"/><texture fileleft="assets/left.png"/></asset></mujoco>'
            (folder / "scene.xml").write_text(xml)
            files = {"assets/finger.stl": b"mesh", "assets/left.png": b"image", "assets/planar-0.obj": b"planar"}
            hashes = {name: hashlib.sha256(value).hexdigest() for name, value in files.items()}
            for name, value in files.items():
                (folder / name).write_bytes(value)
            write_json(folder / "scene.json", {"planar_meshes": {"g": {"file": "assets/planar-0.obj"}}, "asset_sha256": hashes})
            snapshot = Path(tmp) / "inputs"
            definition = SceneDefinition.read(folder, snapshot=snapshot)
            self.assertEqual(definition.assets, hashes)
            for name, data in files.items():
                (folder / name).write_bytes(b"changed")
                with self.subTest(asset=name), self.assertRaisesRegex(ValueError, "asset contents"):
                    SceneDefinition.read(folder)
                self.assertEqual((snapshot / name).read_bytes(), data)
                (folder / name).write_bytes(data)
            (assets / "finger.stl").write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "asset contents"):
                prepare_scene(folder, snapshot)
            # Paired legacy results with matching XML/JSON alone cannot prove the assets.
            native, target = Path(tmp) / "a", Path(tmp) / "b"
            for root, engine in ((native, "mujoco"), (target, "motrixsim")):
                path = recorded_run(root, engine) / "result.json"
                row = json.loads(path.read_bytes())
                del row["scene_assets_sha256"]
                write_json(path, row)
            self.assertEqual(compare(native, target)["tasks"][0]["unverified_scene_cases"], [0])

    def test_replay_checks_length_step_order_and_native_action_hash_before_stepping(self):
        from unittest.mock import Mock
        from mxf.benchmarks.libero.evaluation import replay_actions, WARMUP
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source, output = folder / "source", folder / "out"
            source.mkdir()
            output.mkdir()
            trace = [dict(step=n, action=WARMUP, eef=[0., 0., 0.], success=False) for n in range(-9, 2)]
            checksum = hashlib.sha256(np.asarray([r["action"] for r in trace], dtype="<f8").tobytes()).hexdigest()
            write_json(source / "result.json", dict(steps=1, success=False, termination="horizon", action_sha256=checksum))
            for altered in (trace[:-1], [*trace[:-1], {**trace[-1], "step": 0}],
                            [*trace[:-1], {**trace[-1], "action": [0.] * 7}]):
                env = Mock()
                write_json(source / "trace.json", altered)
                with self.assertRaisesRegex(ValueError, "action trace"):
                    replay_actions(env, source, output, False)
                env.step.assert_not_called()
            write_json(source / "trace.json", trace)
            env.step.return_value = ({"robot0_eef_pos": np.zeros(3)},)
            env.check_success.return_value = False
            result = replay_actions(env, source, output, False)
            self.assertEqual((result["steps"], result["action_sha256"], env.step.call_count), (1, checksum, 11))

    def test_rng_source_belongs_to_requested_suite_and_uses_its_budget(self):
        from mxf.benchmarks.libero.policy import original_forward_offsets
        from mxf.benchmarks.libero import policy_replay_worker
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = recorded_run(folder, "motrixsim") / "result.json"
            run = json.loads((folder / "run.json").read_bytes())
            model = {"model_manifest_sha256": "manifest", "weights_sha256": "weights", "seed": 7}
            self.assertEqual(original_forward_offsets(folder, [0], 1, model), {"0:0": 0})
            for suite, horizon in (("libero_object", 280), ("libero_goal", 300), ("libero_10", 520)):
                write_json(folder / "run.json", {**run, "suite": suite, "max_steps": horizon, "episodes": 2})
                second = path.parent.with_name("state-01")
                second.mkdir(exist_ok=True)
                for root in (path.parent, second):
                    write_json(root / "result.json", {"steps": horizon, "termination": "horizon"})
                self.assertEqual(original_forward_offsets(folder, [0], 2, model, suite=suite)["0:1"], horizon // 5)
                with self.assertRaisesRegex(ValueError, "RNG source"):
                    original_forward_offsets(folder, [0], 2, model)
            config = folder / "request.json"
            args = ["worker", "--config", str(config), "--socket", "sock", "--ready", "ready"]
            for suite, expected in (("libero_10", "accepted"), ("libero_spatial", "offsets")):
                write_json(config, {"rng_suite": suite, "forward_offsets": {"9:49": 30000}, "vla_key": "pi05-libero"})
                fingerprint = hashlib.sha256(config.read_bytes()).hexdigest()
                with patch.object(sys, "argv", [*args, "--identity", fingerprint]), \
                        patch.object(policy_replay_worker, "create_policy", side_effect=ValueError("accepted")), \
                        self.assertRaisesRegex(ValueError, expected):
                    policy_replay_worker.main()

    def test_stove_report_resolves_sources_relative_to_the_recording(self):
        from mxf.benchmarks.libero.diagnostics.stove_report import verify as verify_stove
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            native, before, work = root / "native", root / "before", root / "work"
            after = work / "closed-loop-uv"
            proto = dict(suite="libero_spatial", weights_sha256="w", model_manifest_sha256="m", max_steps=220, policy_seed=7)
            for directory in (native, before, after):
                directory.mkdir(parents=True)
                write_json(directory / "run.json", proto)
                write_json(directory / "policy.json", {"instructions": {"7": directory.name}})
            for path, expected in (("../../before", "Task prompt"), (str(before), "Task prompt"), ("../wrong", "draw offsets")):
                write_json(after / "run.json", dict(proto, tasks=[7], episodes=50, policy_rng_source=path))
                with self.subTest(path=path), self.assertRaisesRegex(ValueError, expected):
                    verify_stove(native, before, work)

    def test_import_checks_joint_and_controller_state_against_the_native_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene = root / "source"
            source = scene / "state-00"
            source.mkdir(parents=True)
            joints = {"arm": {"qpos": [.2], "qvel": [0.]}}
            controller = {"rest": [.1]}
            identity = reset_state_sha256(joints, controller)
            write_json(source / "result.json", {"reset_state_sha256": identity})
            args = SimpleNamespace(wait_for_scenes=0, legacy_osc_reset=False)
            for field in ("qpos", "qvel", "rest"):
                altered = json.loads(json.dumps({"joints": joints, "osc_reset": controller}))
                vector = altered["osc_reset"] if field == "rest" else altered["joints"]["arm"]
                vector[field][0] += .3
                # A copied export may also have had its own digest regenerated.
                receipt = reset_state_sha256(altered["joints"], altered["osc_reset"]) if field == "rest" else identity
                write_json(source / "initial-state.json", {**altered, "initial_state_sha256": "official",
                           "reset_state_sha256": receipt, "fixtures": {}, "fixtures_sha256": fixture_sha256({})})
                output = root / field
                output.mkdir()
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, "reset state differs"):
                    episode_process(args, "0", scene, output, None, [0], None, None,
                                    random.getstate(), np.random.get_state(), None, SceneDefinition(b"<mujoco/>", b"{}"))
                result = json.loads((output / "state-00/result.json").read_text())
                self.assertEqual(result["termination"], "error")

    def test_unverifiable_and_mismatched_resets_do_not_enter_paired_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            native, target = (Path(tmp) / name for name in ("native", "motrix"))
            recorded_run(native, "mujoco")
            path = recorded_run(target, "motrixsim") / "result.json"
            row = json.loads(path.read_text())
            del row["reset_state_sha256"]
            write_json(path, row)
            report = compare(native, target)
            self.assertFalse(report["complete"])
            self.assertEqual(report["tasks"][0]["valid_pairs"], 0)
            self.assertEqual(report["tasks"][0]["unverified_reset_cases"], [0])
            write_json(path, {**row, "reset_state_sha256": "0" * 64})
            with self.assertRaisesRegex(ValueError, "reset state differs"):
                compare(native, target)

    def test_different_scene_or_missing_scoring_proof_excludes_the_pair(self):
        from mxf.benchmarks.libero.goals import TaskGoals

        with self.assertRaisesRegex(ValueError, "no scoring goals"):
            TaskGoals(None, {"goals": []})
        xml = b"<mujoco/>"
        original = SceneDefinition(xml, b'{"goals":[["on","bowl","plate"]]}')
        altered = SceneDefinition(xml, b'{"goals":[]}')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            native, target = root / "native", root / "motrix"
            left = recorded_run(native, "mujoco") / "result.json"
            right = recorded_run(target, "motrixsim") / "result.json"
            row = json.loads(left.read_bytes())
            write_json(left, {**row, "scene_sha256": original.sha256()})
            write_json(right, {**row, "scene_sha256": altered.sha256(), "success": True, "termination": "success"})
            with self.assertRaisesRegex(ValueError, "scoring definition differs"):
                compare(native, target)
            del row["scene_sha256"]
            write_json(right, row)
            report = compare(native, target)
            self.assertFalse(report["complete"])
            self.assertEqual(report["tasks"][0]["unverified_scene_cases"], [0])

    def test_compact_waits_for_the_run_and_each_task_as_it_is_consumed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scenes, output = root / "native", root / "motrix"
            scenes.mkdir()
            output.mkdir()
            processed = []
            def publish(_):
                if not (scenes / "run.json").is_file():
                    write_json(scenes / "run.json", {"suite": "libero_goal", "instructions": {"0": "a", "1": "b"}})
                    return
                index = len(processed)
                folder = scenes / f"task-{index:02}"
                if folder.exists():
                    (folder / "scene.xml").write_text(f"<mujoco model='task-{index}'/>")
                else:
                    folder.mkdir()
                    write_json(folder / "scene.json", {"instruction": ("a", "b")[index]})

            args = SimpleNamespace(scenes=scenes, output=output, suite="libero_goal", tasks=[0, 1], episodes=1,
                                   wait_for_scenes=5, legacy_inertia=False, legacy_osc_reset=False, motrix_solver=None,
                                   extend_stove_burner=False, replay=False, compact=True, episodes_per_process=1,
                                   max_steps=1, project_root=ROOT, manifest=None, gpu=None, policy_rng_source=None)
            with patch("mxf.benchmarks.libero.evaluation.time.sleep", side_effect=publish), \
                    patch("mxf.benchmarks.libero.evaluation.policy_worker", return_value=nullcontext((None, {}))), \
                    patch("mxf.benchmarks.libero.assets.prepare_scene"), \
                    patch("mxf.benchmarks.libero.evaluation.run_episode_process",
                          side_effect=lambda args, index, *rest: processed.append(index)):
                run_motrix(args)
            self.assertEqual(processed, ["0", "1"])
            expected = {str(i): {name: hashlib.sha256((scenes / f"task-{i:02}" / name).read_bytes()).hexdigest()
                                 for name in ("scene.xml", "scene.json")} for i in range(2)}
            self.assertEqual(json.loads((output / "scene-digests.json").read_text()), expected)

    def test_both_policy_endpoints_reject_unregistered_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "locks/libero").mkdir(parents=True)
            model = read_lock("libero/policy.json")
            write_json(root / "locks/libero/policy.json", model)
            different = {**model, "weights_sha256": "0" * 64}
            manifest = root / "other.json"
            write_json(manifest, different)
            with self.assertRaisesRegex(ValueError, "Unregistered"), \
                    policy_worker(root, manifest, {"0": "move"}, 7, root, None):
                self.fail("worker accepted another model")
            request = {"schema": "libero-suite-policy.v1", "vla_key": "pi05-libero",
                       "boundary": "libero-raw256-suite.v1", "seed": 7, "instructions": {"0": "move"},
                       "manifest_path": manifest.name, "model_manifest_sha256": digest(different)}
            with patch("mxf.benchmarks.libero.policy_worker.ROOT", root), self.assertRaisesRegex(ValueError, "Unregistered"):
                create_policy(request)

    def test_only_completed_episodes_enter_paired_rates(self):
        with tempfile.TemporaryDirectory() as tmp:
            native, target = (Path(tmp) / name for name in ("native", "motrixsim"))
            cases = (recorded_run(native, "mujoco"), recorded_run(target, "motrixsim"))
            for case in cases:
                path = case / "result.json"
                row = json.loads(path.read_text())
                for steps, success, reason in ((1, False, "horizon"), (220, True, "horizon"),
                                               (220, False, "success"), (0, True, "success"),
                                               (221, True, "success"), (True, True, "success"),
                                               (1, 1, "success")):
                    with self.subTest(case=case, steps=steps, success=success, reason=reason):
                        write_json(path, {**row, "steps": steps, "success": success, "termination": reason})
                        report = compare(native, target)
                        self.assertFalse(report["complete"])
                        self.assertEqual(report["tasks"][0]["error_cases"], [0])
                        self.assertEqual(report["tasks"][0]["valid_pairs"], 0)
                        self.assertIsNone(report["tasks"][0]["motrixsim_success_rate"])
                write_json(path, row)
            self.assertTrue(compare(native, target)["complete"])
            target_result = cases[1] / "result.json"
            success = {**json.loads(target_result.read_text()), "steps": 1, "success": True, "termination": "success"}
            write_json(target_result, success)
            self.assertEqual(compare(native, target)["motrixsim_success_rate"], 1.)

    def test_report_links_resolve_from_evidence_to_both_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            native, target = root / "old campaign/native", root / "retry/motrixsim"
            cases = (recorded_run(native, "mujoco"), recorded_run(target, "motrixsim"))
            videos = [case / "replay.mp4" for case in cases]
            for video in videos:
                video.touch()
            output = root / "reports/pilot/evidence"
            output.mkdir(parents=True)
            timing = {"verified_replays": 1, "decoded_frames": 220,
                      "environment_seconds_median_ms_per_control_step": 1.,
                      "policy_rpc_seconds_median_ms_per_control_step": 1.}
            result = {"comparison": compare(native, target, relative_to=output), "max_scored_steps": 220,
                      "reference_evidence": {"checked_states": 1, "libero_commit": "revision"},
                      "camera_asset_warmup_min_seconds": None,
                      "rollout_evidence": {"mujoco": timing, "motrixsim": timing}}
            self.assertFalse(Path(result["comparison"]["reference"]).is_absolute())
            markdown = report_text(result, output)
            urls = re.findall(r"\[回放\]\(([^)]+)\)", markdown)
            self.assertIn("%20", urls[0])
            self.assertEqual([(output / unquote(url)).resolve(strict=True) for url in urls], videos)

    def test_geometry_signature_resolves_each_case_asset_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            signatures = []
            for name, payload in (("baseline", b"mesh"), ("inertia", b"mesh"), ("changed", b"different")):
                run = Path(tmp) / name
                case = run / "task-00/state-00"
                case.mkdir(parents=True)
                (run / "mesh.obj").write_bytes(payload)
                template = run / "template.xml"
                template.write_text('<mujoco><asset><mesh file="mesh.obj"/></asset></mujoco>')
                xml = place_fixtures(template, case / "case.xml", {})
                signatures.append(scene_signature(ET.parse(xml), xml.parent))
            self.assertEqual(signatures[0], signatures[1])
            self.assertNotEqual(signatures[0], signatures[2])

    def test_reference_audit_uses_project_lock_without_upstream_git_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "upstream/libero"
            source.mkdir(parents=True)
            (root / "locks").mkdir()
            (source / "catalog.py").write_bytes(b"catalog")
            bddl = source / "goal.bddl"
            bddl.write_bytes(b"plate")
            for filename, files in (("source-files", {"catalog.py": hashlib.sha256(b"catalog").hexdigest()}),
                                    ("git-assets", {"goal.bddl": hashlib.sha1(b"blob 5\0plate").hexdigest()})):
                with gzip.open(root / f"locks/{filename}.json.gz", "wt") as stream:
                    json.dump({"upstream/libero": files}, stream)
            revision = "a" * 40
            write_json(root / "locks/sources.json", [{"destination": "upstream/libero", "revision": revision}])
            write_json(root / "run.json", {"engine": "mujoco", "suite": "libero_spatial", "tasks": []})
            benchmark = SimpleNamespace(get_benchmark_dict=lambda: {"libero_spatial": object})
            with patch.dict(sys.modules, {"libero.libero": SimpleNamespace(benchmark=benchmark)}), \
                    patch.object(sys, "path", sys.path.copy()), \
                    patch("subprocess.check_output", side_effect=AssertionError("unexpected Git lookup")):
                self.assertEqual(verify(root, source, partial=True, project_root=root)["libero_commit"], revision)
                bddl.write_bytes(b"bowl!")
                with self.assertRaisesRegex(ValueError, "locked revision"):
                    verify(root, source, partial=True, project_root=root)

    def test_cached_config_survives_repeated_runs_with_a_read_only_caller_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shared, work = root / "shared", root / "writable"
            shared.mkdir()
            original = shared / "config.yaml"
            original.write_text('{"assets": "shared"}')
            shared.chmod(0o555)
            module = SimpleNamespace()
            with patch.dict(os.environ, LIBERO_CONFIG_PATH=str(shared)), patch.dict(sys.modules):
                sys.modules.pop("libero.libero", None)
                for name in ("first", "second"):
                    source = root / name
                    with native_config(source, work):
                        if name == "first":
                            module.libero_config_path = os.environ["LIBERO_CONFIG_PATH"]
                            module.config_file = str(Path(module.libero_config_path) / "config.yaml")
                            sys.modules["libero.libero"] = module
                        config = Path(module.config_file)
                        self.assertEqual(config.parent.parent, work)
                        self.assertEqual(json.loads(config.read_text())["assets"], str(source / "libero/libero/assets"))
                    self.assertEqual(module.config_file, str(original))
                    self.assertEqual(module.libero_config_path, str(shared))
                    self.assertEqual(os.environ["LIBERO_CONFIG_PATH"], str(shared))
                    self.assertFalse(config.exists())

    def test_native_configs_for_simultaneous_runs_have_independent_lifetimes(self):
        script = """
import os, sys, json
from pathlib import Path
from mxf.benchmarks.libero.native import native_config
source, work = map(Path, sys.argv[1:])
with native_config(source, work):
    config = Path(os.environ["LIBERO_CONFIG_PATH"]) / "config.yaml"
    print(json.dumps([str(config), json.loads(config.read_text())["assets"]]))
"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shared = root / "shared"
            shared.mkdir()
            existing = shared / "config.yaml"
            existing.write_text("existing configuration")
            sources = [root / "first", root / "second"]

            def launch(source):
                return json.loads(subprocess.check_output(
                    [sys.executable, "-B", "-c", script, source, root], cwd=ROOT,
                    env={**os.environ, "LIBERO_CONFIG_PATH": str(shared)}, text=True,
                ))

            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(launch, sources))
            self.assertNotEqual(results[0][0], results[1][0])
            for source, (config, assets) in zip(sources, results):
                self.assertEqual(Path(assets), source / "libero/libero/assets")
                self.assertFalse(Path(config).parent.exists())
            self.assertEqual(existing.read_text(), "existing configuration")
