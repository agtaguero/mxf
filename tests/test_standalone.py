import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET
import zipfile

from mxf.bootstrap import fetch, unpack
from mxf.paths import ROOT, project_file, relative_metadata
from mxf.resources import BENCHMARKS, Missing, read_lock, verified
from mxf.runtime.install import relocate_launchers
from mxf.runtime.mjcf import bundle_xml
from mxf.runtime.runner import paired


class StandaloneBuild(unittest.TestCase):
    def test_every_robocasa_asset_has_a_cloneable_source(self):
        groups = tuple(
            v + "/" for v in read_lock("robocasa/archive-groups.json").values()
        )
        git_files = read_lock("git-assets.json.gz")["upstream/robocasa"]
        for path, size, checksum in read_lock("robocasa/assets.json.gz"):
            if path.startswith(groups) or "robocasa/models/assets/" + path in git_files:
                continue
            self.assertTrue(
                verified(ROOT / "resources/robocasa" / path, size, checksum), path
            )

    def test_installed_entry_points_follow_a_moved_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root / "original"
            scripts = original / "bin"
            scripts.mkdir(parents=True)
            python = scripts / "python"
            python.symlink_to(sys.executable)
            body = "import sys\nprint(sys.argv[1])\n"
            launchers = {
                "direct": f"#!{python} -B\n",
                "wrapped": f"#!/bin/sh\n'''exec' '{python}' \"$0\" \"$@\"\n' '''\n",
            }
            for name, header in launchers.items():
                script = scripts / name
                script.write_text(header + body)
                script.chmod(0o755)
            relocate_launchers(scripts, python)
            relocated = root / "moved checkout"
            original.rename(relocated)
            for name in launchers:
                script = relocated / "bin" / name
                self.assertNotIn(str(original), script.read_text())
                self.assertEqual(
                    subprocess.check_output([script, "argument with space"], text=True),
                    "argument with space\n",
                )

    def test_offline_cache_miss_and_corruption_never_open_the_network(self):
        checksum = hashlib.sha256(b"model").hexdigest()
        with (
            tempfile.TemporaryDirectory(dir=ROOT) as tmp,
            patch(
                "mxf.bootstrap.urlopen",
                side_effect=AssertionError("offline mode opened the network"),
            ),
        ):
            path = Path(tmp) / "model"
            for contents in (None, b"wrong"):
                if contents:
                    path.write_bytes(contents)
                with self.assertRaises(Missing):
                    fetch("https://example.invalid/model", path, checksum, 5, True)
            path.write_bytes(b"model")
            fetch("https://example.invalid/model", path, checksum, 5, True)

    def test_bundle_paths_survive_relocation_after_original_mesh_is_removed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mesh = root / "original.stl"
            mesh.write_bytes(b"mesh")
            scene = root / "first"
            scene.mkdir()
            xml = f'<mujoco><compiler meshdir="{root}"/><asset><mesh file="original.stl"/></asset></mujoco>'
            bundled = bundle_xml(xml, scene)
            self.assertEqual(bundled, bundle_xml(xml))
            self.assertNotIn(str(root), bundled)
            scene.rename(root / "relocated")
            mesh.unlink()
            resource = ET.fromstring(bundled).find("asset/mesh").get("file")
            self.assertEqual((root / "relocated" / resource).read_bytes(), b"mesh")

    def test_clipping_an_archive_to_its_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with zipfile.ZipFile(root / "bad.zip", "w") as archive:
                archive.writestr("../escaped", "wrong destination")
            with self.assertRaises(ValueError):
                unpack(root / "bad.zip", root / "contents")
            self.assertFalse((root / "escaped").exists())
            (root / "contents/link").symlink_to(root, target_is_directory=True)
            with self.assertRaises(ValueError):
                project_file("link/another", root / "contents")

    def test_reference_and_render_results_must_share_a_scored_case(self):
        row = {"task": "test", "seed": 3, "success": False}
        with self.assertRaises(ValueError):
            paired(row, {**row, "seed": 1}, ("task", "seed"), scored=True)
        with self.assertRaises(ValueError):
            paired(row, {**row, "success": None}, ("task", "seed"), scored=True)
        self.assertEqual(
            paired(row, {**row, "success": True}, ("seed",), scored=True)[
                "motrixsim_success"
            ],
            True,
        )

    def test_source_and_package_locks_are_portable(self):
        sources = read_lock("sources.json")
        revisions = {r["destination"]: r for r in sources}
        self.assertEqual(set(revisions), set(read_lock("source-files.json.gz")))
        for spec in sources:
            self.assertFalse(Path(spec["destination"]).is_absolute())
            self.assertTrue(spec["url"].startswith("https://"))
            self.assertRegex(spec["revision"], r"^[0-9a-f]{40}$")
        for bench in BENCHMARKS:
            self.assertIn("upstream/" + bench, revisions)
            for file in read_lock(bench + "/weights.json"):
                self.assertFalse(Path(file["path"]).is_absolute())
                self.assertRegex(file["sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(
            relative_metadata(
                {"resource": str(ROOT / "bootstrap.sh"), "prim": "/World/env_0"}
            ),
            {"resource": "bootstrap.sh", "prim": "/World/env_0"},
        )
