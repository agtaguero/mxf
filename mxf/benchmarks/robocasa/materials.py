"""Bind single-image MJCF cube materials on kitchen surfaces and verify their sources."""

import hashlib
import math
import os
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

from mxf.records import file_sha256


# OpenGL cube lookup directions at each face's (s,t). MuJoCo supplies
# primitive-local coordinates before the geometry's size transform.
def face_point(face, s, t):
    return ((1, -t, -s), (-1, -t, s), (s, 1, t), (s, -1, -t),
            (s, -t, 1), (-s, -t, -1))[face]


def cylinder_uv(face, p):
    x, y, z = p
    a, b, major = ((-z, -y, x), (z, -y, -x), (x, z, y), (x, -z, -y),
                   (x, -y, z), (-x, -y, -z))[face]
    return ((1 + a / major) / 2, (1 + b / major) / 2)


def surface_obj(shape):
    lines = []
    count = 0

    def polygon(points, uv, normals):
        nonlocal count
        for p, tex, n in zip(points, uv, normals, strict=True):
            # Wavefront's v=0 and the first row MuJoCo uploads to its GL
            # cubemap are on opposite edges of the source image.
            for tag, values in (("v", p), ("vt", (tex[0], 1 - tex[1])), ("vn", n)):
                lines.append(tag + " " + " ".join(f"{v:.9g}" for v in values))
        for i in range(1, len(points) - 1):
            ids = [count + j + 1 for j in (0, i, i + 1)]
            lines.append("f " + " ".join(f"{n}/{n}/{n}" for n in ids))
        count += len(points)

    if shape == "box":
        st = [(-1, -1), (-1, 1), (1, 1), (1, -1)]
        for face in range(6):
            polygon([face_point(face, s, t) for s, t in st],
                    [((s + 1) / 2, (t + 1) / 2) for s, t in st], [face_point(face, 0, 0)] * 4)
    elif shape == "cylinder":
        # Split at the cube-map seams. The cylinder's collision shape stays
        # analytic. These triangles and smooth normals are for rendering only.
        segments = 64
        for i in range(segments):
            a, b = [2 * math.pi * j / segments for j in (i, i + 1)]
            x, y, u, v = math.cos(a), math.sin(a), math.cos(b), math.sin(b)
            mid = (a + b) / 2
            face = (0 if math.cos(mid) > 0 else 1) if abs(math.cos(mid)) >= abs(math.sin(mid)) else (2 if math.sin(mid) > 0 else 3)
            ca, cb = max(abs(x), abs(y)), max(abs(u), abs(v))
            for lo, hi, level in ((-1, -ca, 5), (-ca, ca, face), (ca, 1, 4)):
                if math.isclose(lo, hi) and math.isclose(ca, cb):
                    continue
                other_lo, other_hi = {5: (-1, -cb), face: (-cb, cb), 4: (cb, 1)}[level]
                pts = [(x, y, lo), (u, v, other_lo), (u, v, other_hi), (x, y, hi)]
                polygon(pts, [cylinder_uv(level, p) for p in pts], [(xx, yy, 0) for xx, yy, _ in pts])
            for z, cap in ((-1, 5), (1, 4)):
                pts = [(0, 0, z), (x, y, z), (u, v, z)]
                if z < 0:
                    pts.reverse()
                polygon(pts, [cylinder_uv(cap, p) for p in pts], [(0, 0, z)] * 3)
    else:
        raise ValueError(f"Unsupported cube surface {shape}")
    return ("\n".join(lines) + "\n").encode()


def prepare(tree, folder):
    asset = tree.find("asset")
    compiler = tree.find("compiler")
    texture_dir = compiler.get("texturedir", compiler.get("assetdir", "")) if compiler is not None else ""
    textures = {t.get("name"): t for t in tree.findall("asset/texture") if t.get("name")}
    materials = {m.get("name"): m for m in tree.findall("asset/material") if m.get("texture")}
    required, cubes, aliases, unsupported = {}, set(), {}, []
    shapes = {}
    existing = {g.get("name") for g in tree.findall("worldbody//geom")}
    meshes = {m.get("name") for m in tree.findall("asset/mesh")}
    for parent in tree.find("worldbody").iter():
        for geom in list(parent.findall("geom")):
            mat = materials.get(geom.get("material"))
            if mat is None:
                continue
            name = mat.get("texture")
            source = textures.get(name)
            if source is None or not source.get("file"):
                unsupported.append(f"texture_source/{name}")
                continue
            texture_path = (folder / texture_dir / source.get("file")).resolve()
            required[mat.get("name")] = (name, texture_path, folder / texture_dir)
            source.set("file", os.path.relpath(texture_path, folder / texture_dir))
            if source.get("type", "cube") != "cube":
                continue
            if any(k not in {"name", "type", "file"} for k in source.attrib):
                unsupported.append(f"cube_source/{name}")
                continue
            cubes.add(name)
            # MuJoCo ignores 2-D repeat factors for cubemap coordinates.
            mat.set("texrepeat", "1 1")
            shape = geom.get("type", "sphere")
            if shape not in ("box", "cylinder") or not geom.get("name") or mat.get("texuniform", "false") != "false":
                unsupported.append(f"cube_projection/{geom.get('name') or shape}")
                continue
            size = tuple(map(float, geom.get("size", "").split()))
            if len(size) != {"box": 3, "cylinder": 2}[shape] or min(size) <= 0 or "fromto" in geom.attrib:
                unsupported.append(f"cube_dimensions/{geom.get('name')}")
                continue
            scale = size if shape == "box" else (size[0], size[0], size[1])
            key = (shape, scale)
            if key not in shapes:
                mesh = "mxf_cube_" + hashlib.sha256(repr(key).encode()).hexdigest()[:20]
                if mesh in meshes:
                    raise ValueError(f"Cube surface mesh already exists: {mesh}")
                mesh_path = folder / f"mxf-cube-{shape}.obj"
                if not any(kind == shape for kind, _ in shapes):
                    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as tmp:
                        tmp.write(surface_obj(shape))
                    os.replace(tmp.name, mesh_path)
                ET.SubElement(asset, "mesh", name=mesh, file=mesh_path.name, scale=" ".join(map(str, scale)))
                shapes[key] = mesh
            alias = "mxf_cube_visual_" + geom.get("name")
            if alias in existing:
                raise ValueError(f"Cube surface alias already exists: {alias}")
            geometry = {k: v for k, v in geom.attrib.items() if k in
                        ("pos", "quat", "axisangle", "euler", "xyaxes", "zaxis", "rgba", "group", "material")}
            ET.SubElement(parent, "geom", **geometry, name=alias, type="mesh", mesh=shapes[key],
                          mass="0", contype="0", conaffinity="0")
            # RoboCasa renders group 1 and hides its physical group 0. Clearing
            # the native primitive's alpha also hides it in standalone views.
            geom.set("group", "0")
            geom.set("rgba", "0 0 0 0")
            geom.attrib.pop("material")
            aliases[alias] = (geom.get("name"), shape, shapes[key], mat.get("name"), int(geometry.get("group", "0")))
    for name in cubes:
        textures[name].set("type", "2d")
    return required, cubes, aliases, sorted(set(unsupported))


def readback(world, compiled, binding):
    required, cubes, aliases, unsupported = binding
    differences = list(unsupported)
    textures, materials = world.assets.textures, world.assets.materials
    paths, entries = {}, []
    for material, (name, path, base) in sorted(required.items()):
        target = textures.get(name)
        if (target is None or material not in materials or materials[material].texture_name != name or
                target.source.variant != "file" or (base / target.source.value).resolve() != path or not path.is_file()):
            differences.append("texture_binding/" + material)
            continue
        if path not in paths:
            paths[path] = file_sha256(path)
        entries.append((material, name, paths[path]))
    def visit(link):
        yield from link.geoms
        for child in link.children:
            yield from visit(child)

    hierarchy = world.hierarchy
    authored = {g.name: g for g in hierarchy.geoms}
    for body in hierarchy.bodies:
        authored.update((g.name, g) for g in visit(body.link))
    for alias, (original, _, mesh, material, group) in aliases.items():
        geom = compiled.get_geom(alias)
        surface = authored.get(alias)
        if (geom is None or geom.mesh_name != mesh or geom.collision_group or geom.collision_affinity or not geom.visual_only or
                surface is None or surface.visual.material != material or surface.visual.group != group or
                surface.inertial.mass != 0 or original not in authored or authored[original].visual.group != 0):
            differences.append("cube_render_geometry/" + alias)
    return {"schema": "mxf.robocasa.materials.v1", "material_bindings": len(entries), "required_materials": len(required),
            "binding_sha256": hashlib.sha256(repr(entries).encode()).hexdigest(),
            "cube_textures": sorted(cubes), "cube_surfaces": len(aliases),
            "cube_shapes": sorted({a[1] for a in aliases.values()}),
            "mapping_sha256": file_sha256(Path(__file__)), "differences": sorted(set(differences))}
