import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from mxf.records import read_array, write_array, write_json
from mxf.runtime.memory import caller_has_job_limit, ensure_budget, GIB, in_desktop_application
from mxf.episode import policy_record
from mxf.evidence import SCENE_BOUNDS, scene_discrepancies
from mxf.benchmarks.robocasa.diagnostics.conformance import rigid_group_properties


class RuntimeRegressions(unittest.TestCase):
    def test_streamed_trace_is_atomic_and_readable_by_old_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "steps.json"
            write_json(path, [{"step": 0}])
            with self.assertRaises(ValueError):
                with write_array(path) as append:
                    append({"step": 1})
                    append({"step": np.nan})
            self.assertEqual(json.loads(path.read_text()), [{"step": 0}])
            self.assertEqual(list(path.parent.iterdir()), [path])
            with write_array(path) as append:
                for step in range(100):
                    append({"step": step, "targets": np.array([1., 2.])})
            rows = json.loads(path.read_bytes())
            self.assertEqual([r["step"] for r in rows], list(range(100)))
            self.assertEqual(rows[-1]["targets"], [1., 2.])
            self.assertEqual(list(read_array(path)), rows)
            write_json(path, [{"old_record": "末端" * 70000}, *rows])
            self.assertEqual(list(read_array(path)), json.loads(path.read_text()))
            for damaged in ("[{},]", "[{}]", "[]", "[{}]{}", "[{"):
                path.write_text(damaged)
                if damaged in ("[{}]", "[]"):
                    self.assertEqual(list(read_array(path)), json.loads(damaged))
                else:
                    with self.assertRaises(ValueError):
                        list(read_array(path))

    def test_reuses_tighter_external_cgroup_and_rejects_missing_limits(self):
        with (patch("mxf.runtime.memory.group_limits", return_value=(2 * GIB, 0)),
              patch("mxf.runtime.memory.in_desktop_application", return_value=False),
              patch("mxf.runtime.memory.caller_has_job_limit", return_value=True)):
            self.assertEqual(ensure_budget("scene"), 2 * GIB)
        with patch.dict("os.environ", {"MXF_BOUNDED_LAUNCH": "scene"}):
            for bounds in ((None, 0), (2 * GIB, None), (20 * GIB, 0)):
                with self.subTest(bounds=bounds), patch("mxf.runtime.memory.group_limits", return_value=bounds):
                    with self.assertRaises(RuntimeError):
                        ensure_budget("scene")
            with (patch("mxf.runtime.memory.group_limits", return_value=(2 * GIB, 0)),
                  patch("mxf.runtime.memory.in_desktop_application", return_value=True)):
                with self.assertRaises(RuntimeError):
                    ensure_budget("scene")

    def test_login_session_and_desktop_service_are_not_batch_jobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = root / "user.slice" / "session-2.scope"
            job = root / "app.slice" / "evaluation.service"
            editor = root / "app.slice" / "app-editor.service"
            for folder in (session, job, editor):
                folder.mkdir(parents=True)
                (folder / "memory.max").write_text(str(8 * GIB))
            with patch("mxf.runtime.memory.group_paths", return_value=(session, root)):
                self.assertFalse(caller_has_job_limit())
            with patch("mxf.runtime.memory.group_paths", return_value=(job, root)):
                self.assertTrue(caller_has_job_limit())
                self.assertFalse(in_desktop_application())
            with patch("mxf.runtime.memory.group_paths", return_value=(editor, root)):
                self.assertTrue(in_desktop_application())

    def test_rigid_group_parallel_axis_and_massless_parent(self):
        import numpy as np
        parts = [(0, np.zeros(3), np.zeros((3, 3))),
                 (2, np.array([1., 0., 0.]), np.diag([1., 2., 3.])),
                 (2, np.array([-1., 0., 0.]), np.diag([1., 2., 3.]))]
        mass, center, tensor = rigid_group_properties(parts)
        self.assertEqual(mass, 4)
        np.testing.assert_allclose(center, [0, 0, 0])
        np.testing.assert_allclose(tensor, np.diag([2, 8, 10]))

    def test_does_not_admit_shortened_or_invented_termination(self):
        r = dict(backend="motrixsim", rgb_renderer="motrixsim", policy_identity="a" * 64, steps=1,
                 horizon=3, forwards=1, seed=0, end_reason="task_failure", task_failed=True, success=False)
        self.assertIsNotNone(policy_record(r, 3, {}))
        for changes in ({"end_reason": "horizon"}, {"horizon": 1}, {"steps": True}, {"forwards": -1}, {"task_failed": False}):
            self.assertIsNone(policy_record({**r, **changes}, 3, {}))

    def test_state_comparison_requires_every_physical_measurement(self):
        scene = {k: {"count": 1, "max": 0} for k in SCENE_BOUNDS}
        scene.update(missing=[], extra_geoms=[], collision_mask_mismatches=[],
                     cameras={str(i): {"position_m": 0, "rotation_entry": 0, "fovy_deg": 0} for i in range(3)})
        self.assertEqual(scene_discrepancies(scene), [])
        del scene["moving_body_inertia_kg_m2"]
        scene["collision_mask_mismatches"].append("handle")
        self.assertCountEqual(scene_discrepancies(scene), ["moving_body_inertia_kg_m2", "collision_mask_mismatches"])
