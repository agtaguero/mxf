"""Keep small convex RoboCasa mesh geoms in the MotrixSim contact solver."""

from itertools import product
import xml.etree.ElementTree as ET

import numpy as np

from mxf.benchmarks.robodojo.collisions import volume
from mxf.benchmarks.robodojo.convex_cover import ConvexCover
from mxf.geometry import rotation
from mxf.records import file_sha256


MAX_BOX_ERROR_M = 0.0002


def box_corner_error(points, low, high):
    # Distance to a convex solid is convex. The farthest box corner bounds
    # the whole box; distance to a source vertex bounds distance to the solid.
    corners = product(*zip(low, high))
    return max(np.linalg.norm(points - corner, axis=1).min() for corner in corners)


def _obj_surface(path, scale, refquat, refpos=(0., 0., 0.)):
    vertices, triangles = [], []
    with path.open("rb") as source:
        for line in source:
            fields = line.partition(b"#")[0].split()
            if fields[:1] == [b"v"]:
                vertices.append(fields[1:4])
            elif fields[:1] == [b"f"]:
                if fields[-1] == b"\\":
                    return None
                indices = [int(field.split(b"/", 1)[0]) for field in fields[1:]]
                indices = [i - 1 if i > 0 else len(vertices) + i for i in indices]
                triangles.extend((indices[0], a, b) for a, b in zip(indices[1:-1], indices[2:]))

    if len(vertices) < 4 or len(triangles) < 4:
        return None
    points = np.asarray(vertices, dtype=float) - refpos
    if refquat != (1., 0., 0., 0.):
        points = points @ rotation(np.asarray(refquat)[[1, 2, 3, 0]])
    points *= scale
    return points, np.asarray(triangles, dtype=int)


def _tiny_convex_shape(points, faces):
    # The 0.10.1 cooker rejects scaled convex volumes below float32 epsilon.
    if not 0 < volume(points, faces) <= np.finfo(np.float32).eps:
        return None

    # OBJ texture seams can duplicate vertices. Check that the surface is
    # closed and bounds its convex hull before covering it with primitives.
    points, remap = np.unique(points, axis=0, return_inverse=True)
    points -= points.mean(axis=0)
    faces = remap[faces]
    a, b, c = points[faces].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    lengths = np.linalg.norm(normals, axis=1)
    extent = np.ptp(points, axis=0).max()
    valid = lengths > 1e-14 * extent**2
    faces = faces[valid]
    if len(faces) < 4:
        return None
    edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    if np.any(np.unique(edges, axis=0, return_counts=True)[1] != 2):
        return None
    normals = normals[valid] / lengths[valid, None]
    offsets = np.einsum("ij,ij->i", a[valid], normals)
    normals[offsets < 0] *= -1
    # Batch the support-plane test so it never needs the full faces-by-vertices matrix.
    block = max(1, 131072 // len(points))
    for start in range(0, len(normals), block):
        batch = slice(start, start + block)
        if np.any(normals[batch] @ points.T > np.abs(offsets[batch, None]) + 1e-6 * extent):
            return None
    # A nearly rectangular microscopic component only needs one fitted box.
    if extent <= .002 and box_corner_error(points, points.min(axis=0), points.max(axis=0)) <= MAX_BOX_ERROR_M:
        return "box"
    return "cover"


def tiny_convex_obj(path, scale):
    surface = _obj_surface(path, scale, (1., 0., 0., 0.))
    return surface is not None and bool(_tiny_convex_shape(*surface))


def _numbers(values):
    return " ".join(format(x, ".10g") for x in np.ravel(values))


def _convex_pieces(asset, mesh, points, faces):
    # Every face and the interior center span a tetrahedron. Grouping these
    # tetrahedra into convex hulls covers the original convex solid exactly.
    # Keep each point set below the SDK's face limit for a single cooked hull.
    center = points.mean(axis=0)
    centers = points[faces].mean(axis=1)
    remaining = [np.arange(len(faces))]
    parts = []
    while remaining:
        group = remaining.pop()
        indices = np.unique(faces[group])
        if len(indices) > 1024:
            coords = centers[group]
            ordered = group[np.argsort(coords[:, np.ptp(coords, axis=0).argmax()], kind="stable")]
            remaining.extend(np.array_split(ordered, 2))
            continue
        name = f"__mxf_hull_{mesh}_{len(parts)}"
        ET.SubElement(asset, "mesh", name=name, vertex=_numbers(np.vstack((center, points[indices]))))
        parts.append({"type": "mesh", "mesh": name})
    return parts


def _boxes(points, faces):
    cover = ConvexCover(points, faces)
    axes = _numbers(cover.axes[:, :2].T)
    return [{"type": "box", "pos": _numbers(cover.origin + cover.axes @ center),
             "xyaxes": axes, "size": _numbers(half)} for center, half, _ in cover.boxes()]


def preserve_convex_surfaces(tree, folder):
    # These previously verified meshes can also be truncated above the cutoff.
    known = {
        1215: "ce8a0c0830151fb4eae40b4eeb23e5b27f33d7964e89a930aeb73f38af31a2f8",
        8440: "ed7a65542f43c01dbe11d0e86ae5a6ec17e285ee67c4f77acadf84339a637d56",
        767097: "2bbdeabbabd7a17b31276c42be6f6da2d724604e7192325f1e7272eaa6a739aa",
    }
    compiler = tree.find("compiler")
    meshdir = compiler.get("meshdir", compiler.get("assetdir", "")) if compiler is not None else ""
    active, pieces = {}, {}
    world = tree.find("worldbody")
    if world is None:
        return pieces
    parents = {geom: node for node in world.iter() for geom in node.findall("geom")}
    native_ids = {geom: i for i, geom in enumerate(parents)}
    paired = {pair.attrib[key] for pair in tree.findall("contact/pair") for key in ("geom1", "geom2")}
    for geom in parents:
        if (geom.get("mesh") and geom.get("type", "mesh") == "mesh" and
                (int(geom.get("contype", "1")) or int(geom.get("conaffinity", "1")) or geom.get("name") in paired)):
            active.setdefault(geom.get("mesh"), []).append(geom)
    checked = {}
    for mesh in tree.findall("asset/mesh[@file]"):
        geoms = active.get(mesh.get("name"))
        path = folder / meshdir / mesh.get("file")
        if not geoms or path.suffix.lower() != ".obj":
            continue
        scale = tuple(map(float, mesh.get("scale", "1 1 1").split()))
        refquat = tuple(map(float, mesh.get("refquat", "1 0 0 0").split()))
        refpos = tuple(map(float, mesh.get("refpos", "0 0 0").split()))
        key = (path, scale, refquat, refpos)
        if key not in checked:
            surface = _obj_surface(*key)
            digest = known.get(path.stat().st_size)
            shape = None
            parts = []
            if surface is not None:
                points, faces = surface
                if digest and file_sha256(path) == digest:
                    shape = "split" if volume(points, faces) > np.finfo(np.float32).eps else "cover"
                else:
                    shape = _tiny_convex_shape(points, faces)
                if shape == "split":
                    parts = _convex_pieces(tree.find("asset"), mesh.get("name"), points, faces)
                elif shape:
                    parts = _boxes(points, faces)
            checked[key] = shape, parts
        shape, parts = checked[key]
        if not shape:
            continue
        for geom in geoms:
            if shape == "box" and geom.get("group", "0") == "0":
                geom.set("type", "box")
                continue
            original = geom.get("name") or native_ids[geom]
            # Preserve the source mesh for rendering, pose queries and inertial
            # inference. Only the solver uses the invisible replacement pieces.
            pose = {k: geom.get(k) for k in ("pos", "quat", "euler", "axisangle", "xyaxes", "zaxis") if k in geom.attrib}
            frame = ET.SubElement(parents[geom], "frame", pose)
            attrs = {k: v for k, v in geom.attrib.items() if k not in
                     {*pose, "name", "mesh", "type", "size", "mass", "density", "material", "rgba", "group"}}
            pieces[original] = []
            for i, part in enumerate(parts):
                name = f"{original}__mxf_contact_{i}"
                ET.SubElement(frame, "geom", {**attrs, **part, "name": name, "group": "0", "rgba": "0 0 0 0", "mass": "0"})
                pieces[original].append(name)
            geom.set("contype", "0")
            geom.set("conaffinity", "0")
    # Explicit MJCF contact pairs override the ordinary collision masks.
    contact = tree.find("contact")
    if contact is not None:
        for pair in contact.findall("pair"):
            a, b = pair.get("geom1"), pair.get("geom2")
            if a in pieces or b in pieces:
                contact.remove(pair)
                for i, (first, second) in enumerate(product(pieces.get(a, [a]), pieces.get(b, [b]))):
                    attrs = {**pair.attrib, "geom1": first, "geom2": second}
                    if "name" in attrs:
                        attrs["name"] += f"__mxf_{i}"
                    ET.SubElement(contact, "pair", attrs)
    return pieces
