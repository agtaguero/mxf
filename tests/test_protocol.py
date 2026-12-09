import argparse
import ast
from contextlib import contextmanager, nullcontext, redirect_stdout
import io
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from mxf import protocol
from mxf.__main__ import main
from mxf.benchmarks.libero import protocol as libero
from mxf.paths import ROOT
from mxf.benchmarks.robocasa import sampling
from mxf.benchmarks.robodojo import protocol as dojo
from mxf.benchmarks.robodojo import policy as dojo_policy
from mxf.benchmarks.robotwin import protocol as twin
from mxf.records import file_sha256, write_json
from mxf.runtime.runner import read


def options(*args):
    parser = argparse.ArgumentParser()
    protocol.configure(parser)
    return parser.parse_args(args)


def state(n, key=None):
    return {"identity_sha256": "a" * 64, "forward_count": n,
            "rng": {"implementation": "threefry2x32", "key_data": [0, n if key is None else key]}}


class ProtocolTests(unittest.TestCase):
    def test_default_plans_and_order(self):
        for name, groups, per_engine in (("libero", 4, 2000), ("robocasa", 50, 2500),
                                         ("robotwin", 100, 10000), ("robodojo", 162, 6300)):
            with self.subTest(name=name):
                plan = protocol.plan(options(name))
                self.assertEqual((len(plan["groups"]), plan["episodes_per_engine"]), (groups, per_engine))
                self.assertTrue(plan["full_protocol"])
        suite, = protocol.plan(options("libero", "--suite", "libero_object", "--task", "3", "0",
                                       "--episodes", "1"))["groups"]
        self.assertEqual((suite["tasks"], suite["environment_seed"], suite["policy_seed"]), ([0, 3], 7, 0))
        tasks = protocol.plan(options("robocasa", "--task-set", "all"))["groups"]
        self.assertEqual(len(tasks), 317)
        group, = protocol.plan(options("robotwin", "--task", "handover_block", "--configuration", "clean",
                                       "--seed", "2"))["groups"]
        self.assertEqual(group["first_seed"], 300000)
        dojo_plan = protocol.plan(options("robodojo"))
        self.assertEqual(sum(g["candidates"] for g in dojo_plan["groups"]), 8070)
        self.assertEqual(sum(g["episodes"] for g in dojo_plan["groups"] if "missing_motrixsim_particle_feedback" in g), 450)
        self.assertEqual(protocol.plan(options("robodojo", "--engine", "native"))["engines"], ["native"])

    def test_plan_cli_has_no_simulation_or_output_side_effect(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as out:
            dest = Path(tmp) / "new"
            with patch("mxf.runtime.memory.ensure_budget", side_effect=AssertionError):
                self.assertEqual(main(["protocol", "robodojo", "--plan", "--output", str(dest), "--task",
                                       "stack_bowls_random", "--episodes", "1"]), 0)
            self.assertFalse(dest.exists())
            plan = json.loads(out.getvalue())
            self.assertFalse(plan["full_protocol"])
            self.assertEqual(plan["episodes_per_engine"], 3)

    @unittest.skipUnless((ROOT / "upstream/robodojo/task/RoboDojo/config/_task.yml").is_file(), "requires Verified source")
    def test_locked_quotas_equal_the_released_task_settings(self):
        import yaml
        settings = yaml.safe_load((ROOT / "upstream/robodojo/task/RoboDojo/config/_task.yml").read_text())
        for g in protocol.plan(options("robodojo", "--seed", "0"))["groups"]:
            task = settings["tasks"].get(g["task"], {})
            self.assertEqual(g["quota"], task.get("eval_nums", settings["common"]["eval_nums"]))

    @unittest.skipUnless((ROOT / "upstream/robocasa/robocasa/utils/dataset_registry.py").is_file(), "requires RoboCasa source")
    def test_target50_order_matches_the_released_dataset_registry(self):
        source = ROOT / "upstream/robocasa/robocasa/utils/dataset_registry.py"
        assignment = next(node for node in ast.parse(source.read_bytes()).body if isinstance(node, ast.Assign)
                          and any(getattr(target, "id", None) == "TARGET_TASKS" for target in node.targets))
        sets = {kw.arg: ast.literal_eval(kw.value) for kw in assignment.value.keywords}
        expected = [(s, task) for s, tasks in sets.items() for task in tasks]
        groups = protocol.plan(options("robocasa"))["groups"]
        self.assertEqual([(g["task_set"], g["task"]) for g in groups], expected)

    def test_invalid_selections_fail_before_starting_engines(self):
        for arg in (("robodojo", "--task", "stack_bowls", "--episodes", "26"),
                    ("robocasa", "--task", "unregistered"), ("libero", "--task", "3", "3"),
                    ("robotwin", "--seed", "-1"), ("robocasa", "--task-set", "all", "atomic_seen")):
            with self.subTest(arg=arg), self.assertRaises(ValueError):
                protocol.plan(options(*arg))

    def test_libero_rejects_a_paired_engine_with_a_shortened_horizon(self):
        args = options("libero", "--suite", "libero_spatial", "--task", "0", "--episodes", "1")
        group, = protocol.plan(args)["groups"]
        manifest = {k: group[k] for k in ("suite", "tasks", "episodes", "environment_seed", "policy_seed")}
        with (tempfile.TemporaryDirectory() as tmp, patch.object(libero.run, "execute", return_value={"tasks": []})):
            root = Path(tmp)
            for engine in ("native", "motrixsim"):
                episode = root / engine / "task-00/state-00"
                episode.mkdir(parents=True)
                write_json(episode / "result.json", {"success": True, "policy_forwards": 1})
                write_json(root / engine / "run.json", {**manifest, "mode": "closed_loop",
                           "openpi_protocol": True, "max_steps": group["horizon"] if engine == "native" else 5})
                write_json(root / engine / "policy-summary.json", {"model_forwards": 1, "algorithm_resets": 1, "policy_seed": 0})
            with self.assertRaisesRegex(ValueError, "full suite horizon"):
                libero.evaluate_group(group, root, args)

    def test_libero_resume_checks_pairs_and_rebuilds_task_rates(self):
        args = options("libero", "--suite", "libero_spatial", "--task", "0", "--episodes", "1", "--resume")
        plan = protocol.plan(args)
        group, = plan["groups"]
        row = {k: "a" * 64 for k in ("initial_state_sha256", "reset_state_sha256", "fixtures_sha256",
                                       "scene_sha256", "scene_assets_sha256")}
        row.update(task=0, state=0, steps=1, success=True, termination="success")
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            payload = {"group": group, "predecessor_sha256": None, "tasks": [{"task": 0, "prompt": "lift"}],
                       "native": [row], "motrixsim": [{**row, "steps": group["horizon"],
                                                       "success": False, "termination": "horizon"}]}
            write_json(dest / "group.json", payload)
            _, summary = protocol.run_group(libero, group, dest, args, None, plan["engines"])
            self.assertEqual(summary["tasks"][0]["motrixsim_success_rate"], 0)
            self.assertEqual(summary["tasks"][0]["mujoco_only"], 1)
            self.assertEqual(read(dest, "group.json")["tasks"], summary["tasks"])
            for change in ({"termination": "error", "steps": 0}, {"reset_state_sha256": "b" * 64},
                           {"state": 1}, {"task": False}, {"scene_assets_sha256": None}):
                write_json(dest / "group.json", {**payload, "motrixsim": [{**row, **change}]})
                with self.subTest(change=change), self.assertRaises(ValueError):
                    protocol.run_group(libero, group, dest, args, None, plan["engines"])

    def test_interrupted_group_is_retried_and_casa_stream_is_restored(self):
        def fake(group, work, args, *, carry):
            calls.append((group["task"], carry))
            if group["task"] == "OpenDrawer" and len(calls) == 2:
                raise RuntimeError("interrupted scorer")
            return {"native": [{"success": True}], "motrixsim": [{"success": False}],
                    "carry": {"native": state(1), "motrixsim": state(2), "environment": [7]}}

        calls = []
        with (tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()),
              patch("mxf.runtime.memory.ensure_budget"),
              patch("mxf.benchmarks.robocasa.protocol.evaluate_group", side_effect=fake)):
            folder = Path(tmp) / "campaign"
            argv = ["protocol", "robocasa", "--episodes", "1", "--task", "OpenDrawer", "NavigateKitchen",
                    "--output", str(folder)]
            with self.assertRaisesRegex(RuntimeError, "interrupted scorer"):
                main(argv)
            self.assertFalse((folder / "summary.json").exists())
            self.assertEqual(read(folder, "progress.json")["completed_groups"], 1)
            self.assertEqual(main([*argv, "--resume"]), 0)
            self.assertEqual([c[0] for c in calls], ["NavigateKitchen", "OpenDrawer", "OpenDrawer"])
            self.assertIsNone(calls[0][1])
            self.assertEqual(calls[1][1], calls[2][1])
            self.assertEqual(calls[2][1]["motrixsim"], state(2))
            self.assertEqual(read(folder, "summary.json")["episode_totals"]["motrixsim"]["success_rate"], 0)
            self.assertEqual(main([*argv, "--resume"]), 0)
            self.assertEqual(len(calls), 3)
            with self.assertRaisesRegex(ValueError, "same benchmark"):
                main([*argv, "--episodes", "2", "--resume"])

    def test_global_and_gym_reset_rng_round_trip(self):
        import random
        from types import SimpleNamespace
        import numpy as np
        gym = SimpleNamespace(unwrapped=SimpleNamespace(env=SimpleNamespace(rng=np.random.default_rng(7))))
        original = sampling.global_rng()
        try:
            def draw():
                return (random.random(), np.random.random(), gym.unwrapped.env.rng.random())
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)
                write_json(path / "rng.json", sampling.reset_rng(gym))
                expected = draw()
                draw()
                sampling.restore_reset_rng(gym, read(path, "rng.json"))
                self.assertEqual(draw(), expected)
        finally:
            sampling.restore_global_rng(original)

    def test_casa_target_retry_uses_the_completed_native_sequence(self):
        calls = []

        def stage(runtime, module, backend, *argv):
            work = argv[argv.index("--folder") + 1]
            calls.append((work, backend))
            if backend == "mujoco":
                write_json(work / "sampling-after.json", {"native_draw": 17})
            else:
                self.assertEqual(read(work, "sampling-after.json"), {"native_draw": 17})
                raise subprocess.CalledProcessError(1, "target")

        with (tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), patch("mxf.runtime.memory.ensure_budget"),
              patch("mxf.benchmarks.robocasa.protocol.run", side_effect=stage)):
            argv = ["protocol", "robocasa", "--task", "TurnOnSinkFaucet", "--episodes", "1", "--output", str(Path(tmp) / "run")]
            for flags in ([], ["--resume"]):
                with self.assertRaises(subprocess.CalledProcessError):
                    main([*argv, *flags])
            self.assertEqual([backend for _, backend in calls], ["mujoco", "motrixsim", "motrixsim"])
            self.assertEqual(len({folder for folder, _ in calls}), 1)

    def test_policy_discontinuity_and_truncation_are_errors(self):
        row = {"success": False, "end_reason": "horizon", "policy_identity": "a" * 64,
               "policy_stream": {"before": state(1), "after": state(2)}}
        self.assertEqual(protocol.check_policy_stream(row, state(1), 5, 5, 1), state(2))
        for before, steps in ((None, 5), (state(1, 99), 5), (state(1), 4)):
            with self.subTest(before=before, steps=steps), self.assertRaises(ValueError):
                protocol.check_policy_stream(row, before, steps, 5, 1)
        with self.assertRaises(ValueError):
            protocol.rates([{"success": False, "score": float("nan")}])

    def test_libero_uses_original_commands_done_and_rollout_error_denominator(self):
        import numpy as np
        from mxf.benchmarks.libero.comparison import complete_episode
        from mxf.benchmarks.libero.evaluation import rollout
        from mxf.benchmarks.libero.observations import observation_input

        obs = {k: np.zeros((256, 256, 3), dtype=np.uint8) for k in ("agentview_image", "robot0_eye_in_hand_image")}
        obs.update(robot0_eef_quat=np.array([1e-4, 0, 0, 1 - 5e-9]), robot0_eef_pos=np.zeros(3), robot0_gripper_qpos=np.zeros(2))
        self.assertEqual(observation_input(obs)["robot0_eef_quat"].dtype, np.float64)
        command = np.array([1.2, 0, 0, 0, 0, 0, -1.3])
        for fail in (False, True):
            inputs = []
            def step(value):
                inputs.append(value.copy())
                if len(inputs) == 12 and fail:
                    raise RuntimeError("rollout step failed")
                return obs, 0., len(inputs) == 12, {}
            env = SimpleNamespace(step=step, check_success=Mock(side_effect=AssertionError("read upstream done")))
            with tempfile.TemporaryDirectory() as tmp:
                row = rollout(env, Mock(call=Mock(return_value=command)), obs, 20, Path(tmp), False,
                              compact=True, openpi_protocol=True)
            self.assertTrue(complete_episode(row, 20, openpi_protocol=True))
            self.assertEqual((row["termination"], row["steps"]), ("rollout_error", 1) if fail else ("success", 2))
            np.testing.assert_array_equal(inputs[-1], command)
            self.assertEqual(protocol.rates([row])["successes"], int(not fail))

    def test_robotwin_rejects_before_consuming_slot_or_policy_rng(self):
        def evaluate(args, folder, *, ordered_slot, prior_states, native_worker):
            calls.append((args.seed, ordered_slot))
            if args.seed == 10:
                (folder / "expert").mkdir()
                write_json(folder / "expert/result.json", {"task": args.task, "configuration": args.configuration,
                           "seed": args.seed, "ordinal": ordered_slot, "success": False, "mode": "upstream_expert",
                           "physics_backend": "sapien", "end_reason": "planning_failed"})
                raise twin.ExpertRejected()
            if args.seed == 12:
                raise twin.NativeCandidateRejected({"task": "demo", "seed": 12, "ordinal": 1, "stage": "native",
                           "configuration": "clean", "upstream_stage": "setup_demo", "reason": "unstable"})
            case = {"task": "demo", "configuration": "clean", "seed": args.seed, "ordinal": ordered_slot, "policy_horizon": 50}
            for engine, delta in (("native", 1),):
                backend = "sapien" if engine == "native" else engine
                before = read(prior_states[engine].parent, prior_states[engine].name) if prior_states else state(0)
                self.assertEqual(before, state(ordered_slot, ordered_slot * delta))
                (folder / engine).mkdir()
                write_json(folder / engine / "result.json", {**case, "success": False, "end_reason": "horizon",
                           "policy_stream": {"before": before, "after": state(ordered_slot + 1, (ordered_slot + 1) * delta)},
                           "mode": "independent_policy", "rgb_renderer": backend, "physics_backend": backend,
                           "policy_identity": "a" * 64, "instruction_source": "paired_expert",
                           "policy_action_count": 50, "policy_observations": 50, "policy_forwards": 1})
            return {"case": case}

        group = {"task": "demo", "configuration": "clean", "first_seed": 10, "episodes": 2, "horizon": 50}
        calls = []
        with tempfile.TemporaryDirectory() as tmp, patch.object(twin, "execute", side_effect=evaluate):
            result = twin.admit_native(group, Path(tmp), Mock())
        self.assertEqual(calls, [(10, 0), (11, 0), (12, 1), (13, 1)])
        self.assertEqual([r["seed"] for r in result["rejected"]], [10, 12])
        self.assertEqual([r["seed"] for r in result["native"]], [11, 13])
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(twin, "execute", side_effect=subprocess.CalledProcessError(1, "worker")),
              self.assertRaises(subprocess.CalledProcessError)):
            twin.admit_native(group, Path(tmp), Mock())

    def test_robotwin_resume_reuses_native_decisions_after_target_failure(self):
        import random
        calls = []
        reset = {"step": 0, "actors": {}, "actor_velocities": {}, "joint_position": [0], "joint_velocity": [0],
                 "position_targets": [0], "velocity_targets": [0], "gripper_commands": [0, 0]}

        def worker(runtime, module, backend, *argv, **kwargs):
            if module == "mxf.benchmarks.robotwin.sequence":
                work = backend
                group = read(work, "sampling-plan.json")
                def native_stage(items):
                    worker(runtime, "mxf.benchmarks.robotwin.task", *items)
                sampled = twin.admit_native(group, work, native_stage)
                write_json(work / "native-sequence.json", {"group": group, "result": sampled})
                return
            folder = argv[argv.index("--output") + 1]
            seed = argv[argv.index("--seed") + 1]
            ordinal = argv[argv.index("--ordered-slot") + 1]
            stage = folder.name
            folder.mkdir()
            case = dict(task="click_bell", configuration="randomized", ordinal=ordinal, seed=seed,
                        scene_randomization={"fixture": seed}, instruction=f"ring {seed}", joint_order=["joint"],
                        source_revision="revision", asset_receipt_sha256="b" * 64, physics_backend=backend)
            if stage in ("native", "expert"):
                case["sampler_python_rng"] = random.getstate()
            calls.append((seed, stage))
            if stage == "expert":
                admitted = seed != 100000
                row = dict(mode="upstream_expert", success=admitted, check_success=admitted, plan_success=admitted,
                           end_reason="success" if admitted else "planning_failed")
            else:
                expert = argv[argv.index("--policy-reference") + 1]
                self.assertEqual(expert, folder.parent / "expert")
                if seed == 100001 and stage == "native":
                    write_json(folder / "candidate-rejected.json", {**case, "upstream_stage": "before_first_action",
                               "reason": "first action failed", "policy_forwards": 1, "policy_identity": "a" * 64,
                               "policy_stream": {"before": state(0), "after": state(1)}})
                    raise subprocess.CalledProcessError(1, "native")
                if seed == 100003 and stage == "native" and calls.count((seed, stage)) == 1:
                    raise subprocess.CalledProcessError(1, "interrupted native worker")
                if stage == "motrixsim" and calls.count((seed, stage)) == 1 and ordinal == 0:
                    self.assertTrue((folder.parent / "admission.json").is_file())
                    frozen = read(folder.parent.parent, "native-sequence.json")
                    self.assertEqual(frozen["result"]["accepted_seeds"], [100002, 100003])
                    write_json(folder / "candidate-rejected.json", {**case, "upstream_stage": "setup_demo", "reason": "target"})
                    raise subprocess.CalledProcessError(1, "target")
                draws = ordinal + int(stage == "native")
                before = state(draws)
                if draws:
                    prior = argv[argv.index("--prior-policy-state") + 1]
                    self.assertEqual(read(prior.parent, prior.name), before)
                row = dict(mode="independent_policy", rgb_renderer=backend, success=True, end_reason="success",
                           policy_identity="a" * 64, expert_sha256=file_sha256(expert / "result.json"),
                           policy_forwards=1, policy_observations=2, policy_action_count=2, policy_horizon=400,
                           policy_stream={"before": before, "after": state(draws + 1)}, instruction_source="paired_expert")
            write_json(folder / "result.json", {**case, **row})
            write_json(folder / "steps.json", [reset])

        with (tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()),
              patch("mxf.runtime.memory.ensure_budget"), patch.object(twin, "run", side_effect=worker),
              patch("mxf.benchmarks.robotwin.run.run", side_effect=worker)):
            dest = Path(tmp) / "campaign"
            argv = ["protocol", "robotwin", "--task", "click_bell", "--configuration", "randomized",
                    "--episodes", "2", "--output", str(dest)]
            with self.assertRaises(subprocess.CalledProcessError):
                main(argv)
            self.assertFalse(any(stage == "motrixsim" for _, stage in calls))
            with self.assertRaises(subprocess.CalledProcessError):
                main([*argv, "--resume"])
            self.assertFalse((dest / "summary.json").exists())
            self.assertEqual(main([*argv, "--resume"]), 0)
            native_sequence = [(100000, "expert"), (100001, "expert"), (100001, "native"),
                               (100002, "expert"), (100002, "native"), (100003, "expert"), (100003, "native")]
            self.assertEqual(calls, native_sequence * 2 + [
                (100002, "motrixsim"), (100002, "motrixsim"), (100003, "motrixsim")])
            group = dest / "randomized/click_bell"
            result = read(group, "group.json")
            self.assertEqual(result["accepted_seeds"], [100002, 100003])
            self.assertEqual([v["seed"] for v in result["rejected"]], [100000, 100001])
            self.assertEqual(main([*argv, "--resume"]), 0)
            for change in ("seed", "ordinal", "expert_sha256", "rejected"):
                broken = read(group, "group.json")
                if change == "rejected":
                    broken["rejected"].clear()
                else:
                    broken["motrixsim"][1][change] = broken["native"][0][change]
                write_json(group / "group.json", broken)
                with self.subTest(change=change), self.assertRaisesRegex(ValueError, "RoboTwin"):
                    main([*argv, "--resume"])
                self.assertFalse((dest / "summary.json").exists())
                write_json(group / "group.json", result)

    def test_robotwin_observes_every_action_and_accounts_for_rollout_errors(self):
        import numpy as np
        from mxf.benchmarks.robotwin import io as twin_io, task
        from mxf.benchmarks.robotwin import policy as twin_policy
        for engine, fail_at in (("sapien", None), ("sapien", 0), ("motrixsim", 0), ("motrixsim", 3)):
            with self.subTest(engine=engine, fail_at=fail_at), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                reference = root / "expert"
                reference.mkdir()
                expert = dict(success=True, plan_success=True, check_success=True, mode="upstream_expert",
                              physics_backend="sapien", ordinal=0, instruction="ring")
                write_json(reference / "result.json", expert)
                env = SimpleNamespace(take_action_cnt=0, step_lim=5, eval_success=False, set_instruction=Mock())
                env.get_obs = Mock(side_effect=lambda: env.take_action_cnt)
                def step(action, action_type):
                    if env.take_action_cnt == fail_at:
                        raise RuntimeError("test action error")
                    env.take_action_cnt += 1
                env.take_action = step
                episode = SimpleNamespace(env=env, paired_rows=lambda *a: (expert, []), step_index=0, rgb_renderer=engine,
                                          motrix_observation=env.get_obs)
                args = SimpleNamespace(task="click_bell", seed=10, configuration="clean", binding=ROOT / "locks/robotwin/policy.json",
                                       policy_reference=reference, output=root, prior_policy_state=None, ordered_slot=0, engine=engine)
                args.native_session = engine == "sapien"
                policy = Mock(forward_count=0, last_forward={})
                policy.export_state.side_effect = lambda: state(policy.forward_count)
                def predict(obs):
                    policy.forward_count += 1
                    return np.zeros((2, 14))
                policy.predict_chunk.side_effect = predict
                with (patch.object(twin_policy, "JsonPolicyProcess", return_value=nullcontext(policy)),
                      patch.object(twin_io, "observation", side_effect=lambda obs, instruction: obs) as update,
                      patch.object(twin_io, "summary", return_value={})):
                    if fail_at == 0:
                        with self.assertRaisesRegex(RuntimeError, "test action"):
                            task.policy_rollout(episode, args)
                        self.assertEqual((root / "candidate-rejected.json").exists(), engine == "sapien")
                        if engine == "sapien":
                            marker = read(root, "candidate-rejected.json")
                            self.assertEqual((marker["policy_forwards"], marker["policy_stream"]["after"]), (1, state(1)))
                            args.pre_action_retry = (marker, True)
                            with self.assertRaisesRegex(RuntimeError, "test action"):
                                task.policy_rollout(episode, args)
                            self.assertEqual(policy.predict_chunk.call_count, 1)
                            args.pre_action_retry = (marker, False)
                            args.output = root / "retry"
                            args.output.mkdir()
                            env.take_action = lambda *a, **kw: setattr(env, "take_action_cnt", env.take_action_cnt + 1)
                            policy.forward_count = 0
                            self.assertEqual(task.policy_rollout(episode, args)["policy_action_count"], 5)
                    else:
                        row = task.policy_rollout(episode, args)
                        self.assertEqual((row["policy_action_count"], row["policy_observations"]), (5, 5) if fail_at is None else (3, 4))
                        self.assertEqual(row["end_reason"], "horizon" if fail_at is None else "rollout_error")
                        self.assertEqual([c.args[0] for c in update.call_args_list], list(range(row["policy_observations"])))
                        self.assertEqual([c.args[0] for c in policy.predict_chunk.call_args_list], list(range(0, row["policy_observations"], 2)))

    def test_robotwin_camera_export_does_not_sample_an_extra_randomized_frame(self):
        import numpy as np
        import sys
        from mxf.benchmarks.robotwin.task import get_camera_specs

        pose = SimpleNamespace(p=np.zeros(3), q=np.array([1., 0., 0., 0.]), to_transformation_matrix=lambda: np.eye(4))
        mount = SimpleNamespace(name="wrist", entity=SimpleNamespace(pose=pose), get_pose=lambda: pose)
        cam = SimpleNamespace(get_model_matrix=lambda: np.eye(4), get_intrinsic_matrix=lambda: np.eye(3),
                              near=.01, far=10., fovy=1., width=32, height=32)
        cameras = SimpleNamespace(static_camera_name=["head_camera"], static_camera_list=[cam], left_camera=cam,
                                  right_camera=cam, update_wrist_camera=Mock())
        env = SimpleNamespace(cameras=cameras, scene=Mock(), robot=SimpleNamespace(left_camera=mount, right_camera=mount),
                              _update_render=Mock(side_effect=AssertionError("unexpected random lighting draw")))
        with patch.dict(sys.modules, {"sapien": SimpleNamespace(Pose=lambda matrix: pose)}):
            self.assertEqual(set(get_camera_specs(env)), {"head_camera", "left_camera", "right_camera"})
        cameras.update_wrist_camera.assert_called_once_with(pose, pose)
        env.scene.update_render.assert_called_once_with()

    def test_robotwin_retries_the_fifth_pre_action_error_with_its_preceding_rng(self):
        import random

        seeds, replayed, draws, resets = [], [], [], []
        group = {"task": "click_bell", "configuration": "clean", "first_seed": 100000, "episodes": 1, "horizon": 400}

        def reject(args, folder, *, ordered_slot, prior_states, native_worker):
            index = args.seed - group["first_seed"]
            reset = random.getstate()
            draws.append(random.random())
            self.assertEqual(ordered_slot, 0)
            if index:
                prior = prior_states["native"]
                self.assertEqual(read(prior.parent, prior.name), state(index))
            if hasattr(args, "pre_action_retry"):
                marker, replay = args.pre_action_retry
                self.assertEqual(marker["policy_stream"]["before"], state(index))
                self.assertEqual(marker["python_rng_at_reset"], resets[index])
                if replay:
                    replayed.append(args.seed)
                    raise twin.NativeCandidateRejected(marker)
                self.assertEqual(index, 4)
                seeds.append(args.seed)
                return {"case": {"task": args.task, "configuration": args.configuration, "seed": args.seed,
                                 "ordinal": ordered_slot, "policy_horizon": group["horizon"]}}
            seeds.append(args.seed)
            (folder / "expert").mkdir()
            write_json(folder / "expert/result.json", {"sampler_python_rng": reset})
            resets.append(read(folder / "expert")["sampler_python_rng"])
            marker = {"task": args.task, "configuration": args.configuration, "upstream_stage": "before_first_action",
                      "seed": args.seed, "ordinal": 0, "reason": "renderer", "policy_forwards": 1,
                      "policy_identity": "a" * 64, "policy_stream": {"before": state(index), "after": state(index + 1)},
                      "sampler_python_rng": random.getstate(), **({} if legacy else {"python_rng_at_reset": reset})}
            (folder / "native").mkdir()
            write_json(folder / "native/candidate-rejected.json", marker)
            raise twin.NativeCandidateRejected({**marker, "stage": "native"})

        for legacy in (False, True):
            seeds.clear()
            replayed.clear()
            draws.clear()
            resets.clear()
            with (self.subTest(legacy=legacy), tempfile.TemporaryDirectory() as tmp,
                  patch.object(twin, "execute", side_effect=reject),
                  patch.object(twin, "policy_result", return_value=({"success": True}, state(5)))):
                work = Path(tmp)
                with self.assertRaisesRegex(RuntimeError, "5 consecutive"):
                    twin.admit_native(group, work, Mock())
                self.assertFalse((work / "native-sequence.json").exists())
                self.assertEqual(read(work, "native-policy-state.json"), state(4))
                if legacy:
                    next(work.glob("pre-action-retry-*.json")).unlink()
                    (work / "sampler-start.json").unlink()
                random.random()
                result = twin.admit_native(group, work, Mock())
                self.assertEqual(result["accepted_seeds"], [100004])
                self.assertEqual([r["seed"] for r in result["rejected"]], replayed)
                self.assertEqual(replayed, list(range(100000, 100004)))
                self.assertEqual(seeds, [*range(100000, 100005), 100004])
                if not legacy:
                    self.assertEqual(draws[:5], draws[5:])

    def test_robodojo_refills_each_queue_and_tracks_forwards_on_exclusions(self):
        group = {"task": "demo", "seed": 2, "episodes": 2}
        queue = [{"sha256": str(i)} for i in range(3)]

        @contextmanager
        def server(options, log, *, policy_seed, rng_trace):
            self.assertEqual(policy_seed, 0)
            rng_trace.touch()
            yield rng_trace

        def candidate(engine, options, case, identity, trace, output):
            i = options.layout
            with trace.open("a") as stream:
                print(json.dumps({"index": i + 1, "seed": 0, "before": [0, i], "after": [0, i + 1],
                                  "actions": [50, 14], "actions_sha256": "a" * 64}), file=stream)
            if i == (0 if engine == "native" else 1):
                return None, {"layout": i, "reason": "stability"}
            failed = engine == "native" and i == 1
            return {"task": "demo", "seed": 2, "layout": i, "layout_sha256": str(i), "policy_identity": identity,
                    "scorer": "RoboDojo.RewardManager", "instruction": "test", "native_horizon": 10,
                    "success": False, "episode_score": 0 if failed else .5, "policy_actions": 0 if failed else 10,
                    "policy_action_count": 10, **({"error": "invalid observation"} if failed else {}),
                    "end_reason": "horizon", "rgb_renderer": "motrixsim", "mode": "independent_policy"}, None

        with (tempfile.TemporaryDirectory() as tmp, patch.object(dojo, "policy", server),
              patch.object(dojo, "run_candidate", side_effect=candidate)):
            for engine, expected in (("native", [1, 2]), ("motrixsim", [0, 2])):
                rows, rejected = dojo.evaluate_queue(group, Path(tmp), engine, "weights", queue)
                self.assertEqual([r["layout"] for r in rows], expected)
                if engine == "native":
                    self.assertEqual((rows[0]["score"], rows[0]["actions"], rows[0]["error"]),
                                     (0, 0, "invalid observation"))
                self.assertEqual(rows[-1]["prior_forwards"], 2)
                self.assertEqual(rejected[0]["forwards"], 1)
            with tempfile.TemporaryDirectory() as short, self.assertRaisesRegex(ValueError, "queue ended"):
                dojo.evaluate_queue(group, Path(short), "native", "weights", queue[:2])

    def test_robodojo_verified_layout_records_ordinary_errors_and_propagates_fatal_errors(self):
        import sys
        from mxf.benchmarks.robodojo.native_policy import run_layout

        class Broken(Exception):
            broken_envs = {0}

        class Fatal(Exception):
            pass

        class StoreError(Exception):
            pass

        class Unstable(Exception):
            pass

        modules = {"src.eval_client.physx_warning_monitor": SimpleNamespace(PhysXBrokenError=Broken, PhysXFatalError=Fatal),
                   "src.vlm_rubric.result_store": SimpleNamespace(ResultStoreError=StoreError),
                   "utils.cluttered_generator": SimpleNamespace(UnStableError=Unstable)}
        with patch.dict(sys.modules, modules), tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            env = Mock(current_env_seed_map={0: 3}, env_seeds=[3])
            env.obs_manager.instruction = ["lift"]
            monitor = Mock()
            monitor.is_fatal.return_value = False
            monitor.get_broken_envs.return_value = set()
            rejected = {"layout": 3}
            error = ValueError("bad observation")
            env.run_eval.side_effect = error
            self.assertEqual(run_layout(env, monitor, dest, rejected, verified=True), "lift")
            env.record_batch_failure.assert_called_once_with(error)
            env.reset.side_effect = error
            self.assertIsNone(run_layout(env, monitor, dest, rejected, verified=True))
            env.reset.side_effect = None
            env.record_batch_failure.reset_mock()
            with self.assertRaises(ValueError):
                run_layout(env, monitor, dest, rejected, verified=False)
            monitor.is_fatal.return_value = True
            with self.assertRaises(ValueError):
                run_layout(env, monitor, dest, rejected, verified=True)
            monitor.is_fatal.return_value = False
            for error in (Fatal(), StoreError(), OSError(), ConnectionError()):
                env.run_eval.side_effect = error
                with self.subTest(error=type(error)), self.assertRaises(type(error)):
                    run_layout(env, monitor, dest, rejected, verified=True)
            self.assertFalse((dest / "candidate-rejected.json").exists())
            env.run_eval.side_effect = ValueError("unstable body")
            monitor.get_broken_envs.return_value = {0}
            with self.assertRaises(ValueError):
                run_layout(env, monitor, dest, rejected, verified=True)
            self.assertEqual(read(dest, "candidate-rejected.json"), {"layout": 3, "reason": "unstable body"})
            env.record_batch_failure.assert_not_called()

    def test_robodojo_rejection_must_match_layout_and_worker_stage(self):
        args = argparse.Namespace(task="demo", seed=1, layout=0)
        failure = subprocess.CalledProcessError(1, "worker")
        with tempfile.TemporaryDirectory() as tmp, patch.object(dojo, "native_policy", side_effect=failure):
            dest = Path(tmp)
            with self.assertRaises(subprocess.CalledProcessError):
                dojo.run_candidate("native", args, {"sha256": "a"}, "weights", 22, dest)
            marker = {"task": "demo", "seed": 1, "layout": 1, "layout_sha256": "a"}
            write_json(dest / "candidate-rejected.json", marker)
            with self.assertRaisesRegex(ValueError, "different|differs"):
                dojo.run_candidate("native", args, {"sha256": "a"}, "weights", 22, dest)
            marker["layout"] = 0
            write_json(dest / "candidate-rejected.json", marker)
            self.assertEqual(dojo.run_candidate("native", args, {"sha256": "a"}, "weights", 22, dest), (None, marker))

    def test_blocked_particle_groups_stay_in_the_denominator_and_are_reported(self):
        argv = ["protocol", "robodojo", "--task", "fold_clothes", "--seed", "0", "1", "--engine", "motrixsim"]
        with (tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()),
              patch("mxf.runtime.memory.ensure_budget"), patch.object(dojo, "policy", side_effect=AssertionError)):
            dest = Path(tmp) / "partial"
            self.assertEqual(main([*argv, "--output", str(dest)]), 1)
            self.assertEqual(read(dest, "plan.json")["episodes_per_engine"], 50)
            progress = read(dest, "progress.json")
            self.assertEqual((progress["complete"], progress["completed_groups"], len(progress["errors"])), (False, 0, 2))
            self.assertFalse((dest / "summary.json").exists())

    def test_paired_dojo_keeps_native_scores_when_the_target_lacks_particle_feedback(self):
        argv = ["protocol", "robodojo", "--task", "fold_clothes", "--seed", "0", "--episodes", "1"]
        with (tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()),
              patch("mxf.runtime.memory.ensure_budget"),
              patch.object(dojo, "evaluate_group", return_value={"native": [{"success": False, "score": .2}]}) as run,
              patch.object(dojo, "summarize", return_value={"leaderboard": "leaderboard/_summary.md"})):
            dest = Path(tmp) / "paired"
            argv += ["--output", str(dest)]
            self.assertEqual(main(argv), 1)
            self.assertEqual(main([*argv, "--resume"]), 1)
            run.assert_called_once()
            progress = read(dest, "progress.json")
            self.assertEqual(progress["episode_totals"]["native"]["mean_score"], .2)
            self.assertEqual(progress["errors"][0]["engine"], "motrixsim")
            self.assertNotIn("motrixsim", progress["episode_totals"])
            self.assertTrue((dest / "fold_clothes/seed-0/partial.json").is_file())

    def test_motrix_official_videos_include_initial_and_terminal_observations(self):
        import imageio.v2 as imageio
        import numpy as np
        from types import SimpleNamespace
        controller = SimpleNamespace(model=None, data=None, support=None, placement=None, step_count=0, contacted_pairs=set())

        def capture():
            return {cam: np.full((16, 16, 3), 40 * (i + controller.step_count), np.uint8)
                    for i, cam in enumerate(dojo.CAMERAS)}

        def step(action):
            controller.step_count += 1

        joints = SimpleNamespace(low=0., high=1., state=lambda: [0.] * 14, apply=step, committed={})
        score = lambda last: {"success": False, "task_failed": False, "episode_score": 0.}
        predict = lambda state, frames: np.zeros((50, 14), dtype=np.float32)
        with (tempfile.TemporaryDirectory() as tmp, patch.object(dojo_policy, "JointActions", return_value=joints),
              patch.object(dojo_policy, "live_views", return_value=nullcontext((capture, {}))),
              patch.object(dojo_policy, "live_reward", return_value=nullcontext(score)),
              patch.object(dojo_policy, "policy_client", return_value=nullcontext(predict)),
              patch.object(dojo_policy, "camera_receipt", return_value={})):
            dest = Path(tmp)
            args = argparse.Namespace(output=dest, source=dest, policy_max_actions=None, official_videos=True, policy_sha256="a" * 64)
            scene = {"task": "demo", "native_horizon": 2, "control_hz": 25, "instruction": "demo"}
            self.assertEqual(dojo_policy.evaluate(args, controller, scene, {})["policy_action_count"], 2)
            for i, camera in enumerate(dojo.CAMERAS):
                with imageio.get_reader(dest / f"{camera}.mp4") as reader:
                    frames = [frame.mean() for frame in reader]
                np.testing.assert_allclose(frames, [40 * (i + t) for t in range(3)], atol=3)

    @unittest.skipUnless((ROOT / ".runtime/envs/robodojo/bin/python").is_file(), "requires Verified summarizer")
    def test_verified_leaderboard_merges_two_halves_and_checks_three_cameras(self):
        plan = protocol.plan(options("robodojo", "--task", "stack_bowls", "stack_bowls_random",
                                     "--seed", "0", "--engine", "native"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture = root / "camera-fixture"
            fixture.write_bytes(b"video inventory fixture")
            for g in plan["groups"]:
                dest = root / g["key"]
                work = dest / "attempt"
                rows = []
                success = g["task"] == "stack_bowls"
                tag = "success" if success else "fail"
                for i in range(25):
                    scene = work / f"layout-{i:03}/native/official"
                    scene.mkdir(parents=True)
                    if not success and i == 0:
                        rows.append({"layout": i, "success": False, "score": 0., "error": "reset failed"})
                        continue
                    for cam in dojo.CAMERAS:
                        os.link(fixture, scene / f"episode_0000000_{cam}_{tag}.mp4")
                    rows.append({"layout": i, "success": success, "score": 1. if success else .5})
                dojo.collect_videos(work, dest / "videos/native", "native", rows)
                write_json(dest / "group.json", {"native": rows, "videos": "videos"})
            doc = dojo.summarize(plan, root)["leaderboard"]
            table = (root / doc).read_text().split("## pi05-isaac (arx_x5)")[-1]
            self.assertRegex(table, re.compile(r"<nobr>stack_bowls</nobr>\s*\|\s*50(?:\.0+)?\s*\|\s*74(?:\.0+)?\s*\|"))
            self.assertEqual(len(list((root / "leaderboard").rglob("*.mp4"))), 147)
            official = root / "leaderboard/stack_bowls_random/pi05-isaac/arx_x5/0_pi05/run"
            self.assertEqual(read(official, "_result.json")["details"]["0"]["error"], "reset failed")
            self.assertEqual(dojo.summarize(plan, root)["leaderboard"], doc)
