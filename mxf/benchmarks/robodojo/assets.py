"""Compile each distinct USD payload referenced by the released RoboDojo layouts."""

from mxf.paths import ROOT

import argparse
from collections import Counter, defaultdict
import faulthandler
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import resource
import select
import signal
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np

from mxf.records import file_sha256, write_json
from mxf.benchmarks.robodojo.verified import ASSETS, INVENTORY, LAYOUT, SOURCE, instances, object_asset
from mxf.runtime.memory import bind_to_parent, ensure_budget, memory_after_worker


LARGE_MESHES = {"Assets/Object/RoboDojo/Rigid/paper_ball/00001/object.usdz",
                "Assets/Object/RoboDojo/Clutter/piano/00000/object.usdz"}


def triangle_fingerprint(points, chunks):
    """Order-independent corner fingerprint, preserving winding and vertex attributes."""
    total = parity = count = 0
    for indices in chunks:
        for start in range(0, len(indices), 8192):
            tri = np.array(points[indices[start:start + 8192]], dtype="<f4", copy=True)
            if not np.isfinite(tri).all():
                raise ValueError("Nonfinite USD mesh corner")
            tri[tri == 0.] = 0.
            # Move the lexicographically smallest corner to the front. Cyclic
            # indexing preserves the orientation even if vertex IDs were split.
            first = np.lexsort(tuple(tri[:, :, i] for i in reversed(range(tri.shape[2]))), axis=1)[:, :1]
            order = (first + np.arange(3)) % 3
            words = tri[np.arange(len(tri))[:, None], order].view("<u4").reshape(len(tri), -1)
            hashes = np.full(len(words), 14695981039346656037, dtype=np.uint64)
            for column in words.T:
                hashes = (hashes ^ column) * np.uint64(1099511628211)
            hashes ^= hashes >> 31
            hashes *= np.uint64(0xbf58476d1ce4e5b9)
            total = (total + int(hashes.sum(dtype=np.uint64))) % (1 << 64)
            parity ^= int(np.bitwise_xor.reduce(hashes, initial=np.uint64(0)))
            count += len(words)
    return count, total, parity


def source_triangles(mesh, *, face_corners=False):
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
    offsets = np.r_[0, np.cumsum(counts)]
    if offsets[-1] != len(indices) or (counts < 3).any():
        raise ValueError("Invalid USD polygon indices")
    clockwise = mesh.GetOrientationAttr().Get() == "leftHanded"
    for start in range(0, len(counts), 8192):
        sizes = counts[start:start + 8192]
        for size in np.unique(sizes):
            first = offsets[start + np.flatnonzero(sizes == size)]
            for corner in range(1, size - 1):
                a, b = (corner + 1, corner) if clockwise else (corner, corner + 1)
                corners = np.column_stack((first, first + a, first + b))
                yield corners if face_corners else indices[corners]


def source_uv_fingerprint(mesh, points):
    from pxr import UsdGeom

    uv = UsdGeom.PrimvarsAPI(mesh).FindPrimvarWithInheritance("st")
    if not uv or not uv.HasValue():
        return None
    values = np.asarray(uv.ComputeFlattened(), dtype=np.float32).reshape(-1, 2)
    if not len(values):
        return None
    mode = uv.GetInterpolation()
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
    if mode in ("vertex", "varying") and len(values) == len(points):
        return triangle_fingerprint(np.column_stack((points, values)), source_triangles(mesh))
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int32)
    if mode == "uniform" and len(counts) == len(values):
        values = np.repeat(values, counts, axis=0)
    elif mode == "constant" and len(values) == 1:
        values = np.broadcast_to(values, (len(indices), 2))
    elif mode != "faceVarying" or len(values) != len(indices):
        raise ValueError(f"Invalid authored USD texture coordinates on {mesh.GetPath()}")
    return triangle_fingerprint(np.column_stack((points[indices], values)), source_triangles(mesh, face_corners=True))


def compile_asset(path, folder, collider_directory=None):
    from motrixsim import msd
    from pxr import Usd, UsdGeom
    from mxf.benchmarks.robodojo.rigid import import_layout
    from mxf.benchmarks.robodojo.views import resolve_packaged_textures
    from mxf.benchmarks.robodojo.materials import source_colors, unassigned_subset_name

    wrapper = folder / "asset.usda"
    stage = Usd.Stage.CreateNew(str(wrapper))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    root = stage.DefinePrim("/Asset")
    if not root.GetReferences().AddReference(str(path)) or stage.GetCompositionErrors():
        raise ValueError(f"USD composition failed for {path}")
    stage.SetDefaultPrim(root)
    stage.GetRootLayer().Save()
    print(f"Importing composed USD {path.name} ({path.stat().st_size} bytes)", flush=True)
    world, _, gltf = import_layout(wrapper)
    collision = {}
    if collider_directory is not None:
        from mxf.benchmarks.robodojo.collisions import bind_hulls, hull_readback
        original = json.loads((collider_directory / "native-collider.json").read_bytes())
        if original["asset_sha256"] != file_sha256(path):
            raise ValueError("PhysX collider belongs to a different released object")
        binding = bind_hulls(world, collider_directory, original["native_collision_hulls"])
        collision = hull_readback(collider_directory, original, {"native_collision_hulls": binding})
        if not collision["compiled_hulls"] or collision["unverified_shapes"]:
            raise ValueError("Incomplete original PhysX collision shape transfer")
    print("Converted USD mesh and material buffers", flush=True)
    unpacked = resolve_packaged_textures(world, folder / "textures")
    texture_files = {}
    for item in world.assets.textures.values():
        if item.source.variant == "file":
            src = Path(str(item.source.value))
            if src not in texture_files:
                texture_files[src] = file_sha256(src)
    model = msd.build(world)
    print(f"Built target scene with {len(model.geom_names)} geometries", flush=True)
    names = {n for n in model.geom_names if n}
    if collision:
        from motrixsim import SceneData
        from mxf.benchmarks.robodojo.collisions import solver_shapes
        data = SceneData(model)
        model.forward_kinematic(data)
        collision["solver_shapes"] = solver_shapes(model, data, collider_directory, binding)
    meshes = world.assets.meshes
    native_meshes, compared_meshes, native_triangles, matched_triangles, matched_topology = 0, 0, 0, 0, 0
    issues, uv_meshes, matched_uv = [], 0, 0
    primitives = {}
    xforms = UsdGeom.XformCache()
    shape_types = {"Cube": "GeomCuboid", "Sphere": "GeomSphere", "Capsule": "GeomCapsule", "Cylinder": "GeomCylinder",
                   "Cone": "GeomCone", "Plane": "GeomPlane"}
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        shape = prim.GetTypeName()
        if shape in shape_types:
            name = str(prim.GetPath())
            target = model.get_geom(name) if name in names else None
            native_size = None
            scales = np.linalg.norm(np.array(xforms.GetLocalToWorldTransform(prim))[:3, :3], axis=1)
            if shape == "Cube":
                native_size = scales * UsdGeom.Cube(prim).GetSizeAttr().Get() / 2
            elif shape == "Sphere":
                native_size = [max(scales) * UsdGeom.Sphere(prim).GetRadiusAttr().Get(), 0., 0.]
            elif shape in ("Capsule", "Cylinder"):
                primitive = getattr(UsdGeom, shape)(prim)
                ax = "XYZ".index(primitive.GetAxisAttr().Get())
                native_size = [max(np.delete(scales, ax)) * primitive.GetRadiusAttr().Get(),
                               scales[ax] * primitive.GetHeightAttr().Get() / 2, 0.]
            actual_type = type(target).__name__
            actual_size = np.asarray(target.size).tolist() if target is not None else None
            primitives[name] = {"native_type": shape, "target_type": actual_type, "target_size": actual_size,
                                "native_half_sizes": np.asarray(native_size).tolist() if native_size is not None else None}
            if actual_type != shape_types[shape]:
                issues.append(name + "/primitive_type")
            elif native_size is not None and not np.allclose(native_size, actual_size, rtol=1e-5, atol=1e-6):
                issues.append(name + "/primitive_dimensions")
            continue
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float32)
        if not points.size:
            continue
        native_meshes += 1
        path_name = str(prim.GetPath())
        subset_names = {str(c.GetName()) for c in prim.GetFilteredChildren(Usd.TraverseInstanceProxies()) if c.IsA(UsdGeom.Subset)}
        subsets = {path_name + "_" + n for n in (*subset_names, unassigned_subset_name(subset_names))}
        # usd2msd can keep a whole-mesh collision carrier in addition to the
        # material subsets used by the renderer. Compare that partition once.
        candidates = (subsets & names) or ({path_name} & names)
        geoms = [model.get_geom(n) for n in candidates]
        buffers = [g.mesh_name for g in geoms if getattr(g, "mesh_name", None)]
        expected = int(np.maximum(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) - 2, 0).sum())
        native_triangles += expected
        if not buffers or not all(k in meshes and meshes[k].source.variant == "buffer" for k in buffers):
            issues.append(path_name + "/missing_mesh")
            continue
        compared_meshes += 1
        actual, minima, maxima = 0, [], []
        target_sum = target_xor = 0
        uv_count = uv_sum = uv_xor = 0
        expected_uv = source_uv_fingerprint(mesh, points)
        uv_meshes += expected_uv is not None
        for key in buffers:
            data = meshes[key].source.value["data"]
            vertices = data.vertices
            if not len(vertices) or not np.isfinite(vertices).all():
                raise ValueError(f"Invalid vertex buffer for {path_name}")
            actual += data.triangle_count
            triangles = np.asarray(data.triangles).reshape(-1, 3)
            _, hsum, hxor = triangle_fingerprint(vertices, [triangles])
            if expected_uv is not None and data.texcoord is not None and len(data.texcoord) == len(vertices):
                n, s, x = triangle_fingerprint(np.column_stack((vertices, data.texcoord)), [triangles])
                uv_count, uv_sum, uv_xor = uv_count + n, (uv_sum + s) % (1 << 64), uv_xor ^ x
            target_sum = (target_sum + hsum) % (1 << 64)
            target_xor ^= hxor
            minima.append(vertices.min(axis=0))
            maxima.append(vertices.max(axis=0))
        if actual != expected:
            issues.append(path_name + "/triangle_count")
        else:
            matched_triangles += expected
            if triangle_fingerprint(points, source_triangles(mesh)) == (actual, target_sum, target_xor):
                matched_topology += 1
            else:
                issues.append(path_name + "/triangle_corners_or_winding")
        if expected_uv is not None:
            if expected_uv == (uv_count, uv_sum, uv_xor):
                matched_uv += 1
            else:
                issues.append(path_name + "/triangle_texture_coordinates")
        if not (np.allclose(points.min(axis=0), np.min(minima, axis=0), rtol=1e-5, atol=1e-6) and
                np.allclose(points.max(axis=0), np.max(maxima, axis=0), rtol=1e-5, atol=1e-6)):
            issues.append(path_name + "/local_bounds")
    records = gltf["materials"]
    original_colors = source_colors(stage)
    imported_colors = {prim: r["imported_linear_rgba"] for r in records.values() for prim in r["prims"]}
    if set(original_colors) != set(imported_colors) or any(
            not np.allclose(value, imported_colors[key], rtol=1e-5, atol=1e-6) for key, value in original_colors.items()):
        raise ValueError("Composed asset and imported glTF shader colors differ")
    return {"status": "compiled", **({"native_collision_readback": collision} if collision else {}),
            "native_meshes": native_meshes, "mesh_buffers_compared": compared_meshes,
            "analytical_primitives": primitives, "source_gltf_materials": len(original_colors),
            "target_geometries": len(names), "source_triangles": native_triangles,
            "triangles_in_matching_meshes": matched_triangles, "matching_triangle_topology_meshes": matched_topology,
            "meshes_with_source_uvs": uv_meshes, "matching_triangle_uv_meshes": matched_uv,
            "mesh_differences": issues,
            "gltf_materials_checked": len(records), "gltf_texture_bindings": sum(len(r["textures"]) for r in records.values()),
            "unverified_shader_inputs": sorted({k for r in records.values() for k in r["unverified_inputs"]}),
            "packaged_texture_hashes": sorted({e["sha256"] for e in unpacked}),
            "compiled_texture_hashes": sorted(set(texture_files.values()))}


def measure_worker(command, cwd, env, stream, timeout):
    start = time.monotonic()
    with subprocess.Popen(command, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT) as child:
        handle = os.pidfd_open(child.pid)
        try:
            done = select.poll()
            done.register(handle, select.POLLIN)
            expired = not done.poll(timeout * 1000)
            if expired:
                signal.pidfd_send_signal(handle, signal.SIGKILL)
            _, status, usage = os.wait4(child.pid, 0)
            child.returncode = os.waitstatus_to_exitcode(status)
        finally:
            if child.returncode is None:
                try:
                    signal.pidfd_send_signal(handle, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait()
            os.close(handle)
    return {"worker_exit": child.returncode, "timeout": expired, "wall_seconds": time.monotonic() - start,
            "peak_rss_kib": usage.ru_maxrss, "cpu_seconds": usage.ru_stime + usage.ru_utime}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--project-root", type=Path, default=ROOT)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--asset", action="append", help="Exact released object path")
    p.add_argument("--native-collider-cache", type=Path, default=Path(".cache/robodojo-native-colliders"),
                   help="PhysX convex pieces keyed by the official object SHA-256")
    p.add_argument("--timeout", type=int, default=180)
    p.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    p.add_argument("--worker-profile", choices=("assets", "large_assets"), help=argparse.SUPPRESS)
    p.add_argument("--workspace", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker_profile and args.worker is None:
        p.error("A worker memory profile requires a parent scanner")
    profile = args.worker_profile or ("large_assets" if not args.asset or LARGE_MESHES.intersection(args.asset) else "assets")
    limit = ensure_budget(profile)
    if args.timeout < 1:
        p.error("Timeout must be positive")
    if args.worker is not None:
        bind_to_parent(args.worker)
        faulthandler.dump_traceback_later(120, repeat=True)
        name, = args.asset
        path = (args.source / name).resolve(strict=True)
        collider = args.native_collider_cache / file_sha256(path)
        measured = compile_asset(path, args.workspace.resolve(strict=True), collider if collider.is_dir() else None)
        write_json(args.output, {"asset": name, "sha256": file_sha256(path), **measured,
                                 "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
        return
    from mxf.benchmarks.robodojo.verified_binding import bound_inventory

    sys.path.insert(0, str(args.project_root.resolve(strict=True)))
    root, inventory, _ = bound_inventory(args.source)
    root = root.resolve(strict=True)
    by_name = {r["path"]: r for r in inventory}
    queues = defaultdict(set)
    for row in inventory:
        m = LAYOUT.fullmatch(row["path"])
        if m:
            for (kind, category, index), item in instances(json.loads((root / row["path"]).read_bytes())):
                queues[m[2], int(m[1])].add(object_asset(root, kind, category, index, item).as_posix())
    all_names = set.union(*queues.values())
    names = sorted(set(args.asset) if args.asset else all_names)
    if set(names) - all_names:
        p.error("Asset is outside the released candidate layouts")
    version = {k: importlib.metadata.version(k) for k in ("motrixsim", "usd2msd", "usd-core")}
    collider_cache = args.native_collider_cache.resolve()
    colliders = {}
    for name in sorted(all_names):
        expected = by_name[name]["lfs_sha256"]
        directory = collider_cache / expected
        if directory.is_dir():
            path = directory / "native-collider.json"
            record = json.loads(path.read_bytes())
            digest = file_sha256(directory / "native-collision-hulls.npz")
            if record["asset_sha256"] != expected or record["native_collision_hulls"]["sha256"] != digest:
                raise ValueError(f"Changed PhysX collision data for {name}")
            colliders[name] = {"asset_sha256": expected, "record_sha256": file_sha256(path), "hulls_sha256": digest}
    version["native_colliders"] = colliders
    package_root = ROOT / "mxf"
    sources = {path.relative_to(package_root).as_posix(): path.read_bytes() for path in package_root.rglob("*.py")}
    code = {f: hashlib.sha256(raw).hexdigest() for f, raw in sources.items()}
    from mxf.benchmarks.robodojo.mdl import cache_root, FILES
    mdl_root = cache_root()
    os.environ["MXF_ROBODOJO_MDL_CACHE"] = str(mdl_root)
    version["camera_materials"] = {name: file_sha256(mdl_root / name) for name in FILES if (mdl_root / name).is_file()}
    recipe = hashlib.sha256(json.dumps([version, code], sort_keys=True).encode()).hexdigest()
    work = args.runs.resolve() / recipe[:16]
    package = work / "source/mxf"
    package.mkdir(parents=True, exist_ok=True)
    frozen_colliders = work / "native-colliders"
    for spec in colliders.values():
        key = spec["asset_sha256"]
        destination = frozen_colliders / key
        destination.mkdir(parents=True, exist_ok=True)
        for name, checksum in (("native-collider.json", spec["record_sha256"]), ("native-collision-hulls.npz", spec["hulls_sha256"])):
            target = destination / name
            if not target.is_file():
                shutil.copyfile(collider_cache / key / name, target)
            if file_sha256(target) != checksum:
                raise ValueError(f"Frozen PhysX cooker evidence changed for {key}")
    for name, raw in sources.items():
        path = package / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_file():
            if file_sha256(path) != code[name]:
                raise ValueError(f"Changed frozen object compiler {path}")
        else:
            path.write_bytes(raw)
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(str(Path(p).resolve())
                   for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p)}
    result = {}
    for name in names:
        expected = by_name[name]["lfs_sha256"]
        key = hashlib.sha256(name.encode()).hexdigest()[:20]
        receipt, log = work / f"{key}.json", work / f"{key}.log"
        cached = json.loads(receipt.read_bytes()) if receipt.is_file() else {}
        if not (cached.get("asset") == name and cached.get("sha256") == expected and cached.get("status") == "compiled"):
            cmd = [sys.executable, "-B", "-m", "mxf.benchmarks.robodojo.assets", "--worker", str(os.getpid()),
                   "--source", str(root), "--asset", name, "--runs", str(work), "--output", str(receipt),
                   "--worker-profile", profile, "--native-collider-cache", str(frozen_colliders)]
            measurement = {}
            try:
                with TemporaryDirectory(dir=work, prefix=f"{key}-") as directory, log.open("w") as stream:
                    measurement = measure_worker([*cmd, "--workspace", directory], package.parent, environment, stream, args.timeout)
                if measurement["timeout"]:
                    raise ValueError(f"Object compiler exceeded {args.timeout} seconds")
                if measurement["worker_exit"] != 0:
                    raise ValueError(f"Object compiler exited {measurement['worker_exit']}")
                cached = json.loads(receipt.read_bytes())
                if (cached["asset"], cached["sha256"]) != (name, expected):
                    raise ValueError(f"Object identity changed for {name}")
            except (OSError, subprocess.SubprocessError, ValueError) as error:
                cached = {"asset": name, "sha256": expected, "status": "failed", "reason": str(error), "log": str(log)}
            cached.update(measurement)
            cached["memory_limit_bytes"] = limit
            write_json(receipt, cached)
        result[name] = {**cached, "receipt_sha256": file_sha256(receipt)}
    variants = [{"configuration": config, "eval_seed": seed, "referenced": len(assets),
                 "compiled": sum(result.get(n, {}).get("status") == "compiled" for n in assets),
                 "mesh_differences": sum(bool(result.get(n, {}).get("mesh_differences")) for n in assets)}
                for (config, seed), assets in sorted(queues.items())]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    counts = dict(Counter(r["status"] for r in result.values()))
    write_json(args.output, {"schema": "mxf.robodojo.object-imports.v1", "source": SOURCE, "assets": ASSETS,
               "inventory_sha256": INVENTORY, "versions": version, "importer": code, "available": len(all_names),
               "recipe_sha256": recipe, "receipt_directory": os.path.relpath(work, args.output.parent.resolve()),
               "tested": len(result), "status_counts": counts, "objects": result, "variants": variants,
               "memory_limit_bytes": limit, "after_worker_exit": memory_after_worker()})
    print(json.dumps({"available": len(all_names), "tested": len(result), **counts}), flush=True)
    if counts.get("failed"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
