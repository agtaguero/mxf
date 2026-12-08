import hashlib
import io
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET
import zipfile

from mxf.bootstrap import Installer, fetch, unpack
from mxf.benchmarks.robodojo.kit import EXTENSIONS, install_extensions, tree_digest
from mxf.paths import ROOT, project_file, relative_metadata
from mxf.resources import BENCHMARKS, Missing, read_lock, verified
from mxf.runtime.cuda import install_render_runtime
from mxf.runtime.install import relocate_launchers
from mxf.runtime.mjcf import bundle_xml
from mxf.runtime.runner import paired


class StandaloneBuild(unittest.TestCase):
    def test_offline_kit_install_preserves_the_plugin_and_its_library_link(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            installer = SimpleNamespace(root=root, offline=True, downloads=root / "downloads")
            installer.downloads.mkdir()
            archive = installer.downloads / "kit.zip"
            plugin = zipfile.ZipInfo("bin/plugin.so")
            plugin.external_attr = 0o100755 << 16
            alias = zipfile.ZipInfo("bin/alias.so")
            alias.external_attr = 0o120777 << 16
            with zipfile.ZipFile(archive, "w") as bundle:
                bundle.writestr(plugin, b"plugin")
                bundle.writestr(alias, b"plugin.so")
                bundle.writestr("config/extension.gen.toml", b"upstream")
            metadata = root / "registered.toml"
            metadata.write_text("registered")
            expected = root / "expected"
            (expected / "bin").mkdir(parents=True)
            (expected / "bin/plugin.so").write_bytes(b"plugin")
            (expected / "bin/plugin.so").chmod(0o755)
            (expected / "bin/alias.so").symlink_to("plugin.so")
            (expected / "config").mkdir()
            (expected / "config/extension.gen.toml").write_bytes(metadata.read_bytes())
            spec = {
                "id": "kit-1", "archive": archive.name, "url": "https://example.invalid/kit",
                "size": archive.stat().st_size, "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                "registry_metadata": metadata.name, "tree_sha256": tree_digest(expected),
            }
            with patch("mxf.benchmarks.robodojo.kit.read_lock", return_value=[spec]):
                install_extensions(installer)
                installed = root / EXTENSIONS / spec["id"]
                self.assertTrue((installed / "bin/alias.so").is_symlink())
                (installed / "bin/plugin.so").unlink()
                install_extensions(installer)
                self.assertEqual(tree_digest(installed), tree_digest(expected))
                archive.unlink()
                install_extensions(installer)

    def test_renderer_restores_its_pinned_library_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            installer = SimpleNamespace(root=root, offline=True, downloads=root / "downloads")
            installer.downloads.mkdir(parents=True)
            site = root / "site-packages"
            libs = site / "motrixsim_core.libs"
            libs.mkdir(parents=True)
            payload = b"pinned runtime"
            member = tarfile.TarInfo("cuda/lib/libcudart.so.12.8")
            member.size = len(payload)
            archive = installer.downloads / "cudart.tar.xz"
            with tarfile.open(archive, "w:xz") as packed:
                packed.addfile(member, io.BytesIO(payload))
            release = {
                "name": archive.name, "url": "https://example.invalid/cudart",
                "size": archive.stat().st_size, "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                "runtime_library": {
                    "member": member.name, "soname": "libcudart.so.12",
                    "size": len(payload), "sha256": hashlib.sha256(payload).hexdigest(),
                },
            }
            target = libs / release["runtime_library"]["soname"]
            with patch("mxf.runtime.cuda.read_lock", return_value=[release]):
                install_render_runtime(installer, site)
                self.assertEqual(target.read_bytes(), payload)
                target.write_bytes(b"x" * len(payload))
                install_render_runtime(installer, site)
                self.assertEqual(target.read_bytes(), payload)
                archive.unlink()
                install_render_runtime(installer, site)

    def test_invalid_robocasa_archive_is_reported_offline_and_replaced_once_online(self):
        with tempfile.TemporaryDirectory() as tmp, patch(
            "mxf.bootstrap.read_lock", return_value={"textures": "textures"}
        ):
            root = Path(tmp)
            installer = Installer(root, offline=True)
            installer.downloads.mkdir(parents=True)
            item = {
                "name": "textures.zip", "benchmark": "robocasa", "group": "textures",
                "destination": "assets/robocasa", "url": "https://example.invalid/textures",
            }
            payload = b"original"
            inventory = [("textures/image.png", len(payload), hashlib.sha256(payload).hexdigest())]
            archive = installer.downloads / item["name"]
            with zipfile.ZipFile(archive, "w") as packed:
                packed.writestr("textures/image.png", b"modified")
            dest = root / item["destination"] / "textures/image.png"
            with patch("mxf.bootstrap.urlopen", side_effect=AssertionError("network opened")):
                with self.assertRaisesRegex(Missing, "invalid cached archive"):
                    installer.archive(item, inventory)
                self.assertFalse(dest.exists())
            response = io.BytesIO()
            with zipfile.ZipFile(response, "w") as packed:
                packed.writestr("textures/image.png", payload)
            response.seek(0)
            installer.offline = False
            with patch("mxf.bootstrap.urlopen", return_value=response) as download:
                installer.archive(item, inventory)
                installer.archive(item, inventory)
                download.assert_called_once()
            self.assertEqual(dest.read_bytes(), payload)

    def test_policy_startup_receives_the_bound_port_or_reports_early_exit(self):
        from mxf.benchmarks.robodojo.run import policy

        args = SimpleNamespace(task="stack_bowls", seed=0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)

            def command(*options):
                fd = options[options.index("--ready-fd") + 1]
                script = f"import os; os.write({fd}, (43101).to_bytes(2, 'big'))"
                return [sys.executable, "-c", script], None

            with patch("mxf.benchmarks.robodojo.run.command", side_effect=command):
                with policy(args, path / "ready.log") as port:
                    self.assertEqual(port, 43101)
            with (
                patch("mxf.benchmarks.robodojo.run.command", return_value=([sys.executable, "-c", "pass"], None)),
                self.assertRaisesRegex(RuntimeError, "exited before listening"),
                policy(args, path / "failed.log"),
            ):
                self.fail("A closed readiness channel should prevent the episode from starting")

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

    def test_libero_report_links_only_to_files_from_the_current_run(self):
        import json
        import re
        from mxf.benchmarks.libero import report

        episode = {"task_index": 0, "episode_index": 0, "success": True}
        summary = {"successes": 1, "reference_successes": 0, "suites": {}}
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "report"
            argv = ["mxf.full_report", "scored", "scenes", "reference", str(output)]
            with patch.object(report, "collect", return_value=([episode], summary)), patch("sys.argv", argv):
                report.main()

            self.assertCountEqual(
                [path.name for path in output.iterdir()],
                ["report.md", "episodes.jsonl", "results.json"],
            )
            self.assertEqual(json.loads((output / "episodes.jsonl").read_text()), episode)
            self.assertEqual(json.loads((output / "results.json").read_text()), summary)
            links = re.findall(r"\[[^]]*\]\(([^)]+)\)", (output / "report.md").read_text())
            self.assertCountEqual(links, ["episodes.jsonl", "results.json"])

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
