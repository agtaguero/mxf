"""Match MuJoCo's first OBJ shape when importing visual-only kitchen meshes."""

import hashlib
import mmap
import os
from pathlib import Path
import re
import struct
import tempfile

import numpy as np

from mxf.geometry import rotation
from mxf.records import file_sha256


_FACE = re.compile(rb"^[ \t]*f[ \t]+", re.MULTILINE)
_SHAPE = re.compile(rb"^[ \t]*[og](?:[ \t\r\n]|$)", re.MULTILINE)
_VERTEX = re.compile(rb"^[ \t]*v(?:t|n|p)?[ \t]+[^\n]*(?:\n|$)", re.MULTILINE)
_OBJ_Z = re.compile(rb"^([ \t]*v[ \t]+\S+[ \t]+\S+[ \t]+)([^\s#]+)")


def first_visual_shape(source, folder):
    if not source.stat().st_size:
        return None
    with source.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
        first = _FACE.search(data)
        boundary = first and _SHAPE.search(data, first.end())
        if not boundary or not _FACE.search(data, boundary.end()):
            return None
        # MuJoCo keeps every OBJ vertex, normal and UV but only the faces of
        # the first shape. Some appliance exports append collision proxies as
        # additional shapes to each of their independently moving visual parts.
        target = folder / ("motrix-visual-" + hashlib.sha256(data).hexdigest() + ".obj")
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            staged = Path(tmp) / "visual.obj"
            with staged.open("wb") as out, memoryview(data) as contents:
                out.write(contents[:boundary.start()])
                for vertex in _VERTEX.finditer(data, boundary.start()):
                    out.write(contents[vertex.start():vertex.end()])
            os.replace(staged, target)
        return target


def bind_visual_shapes(tree, folder):
    visual, physical = set(), set()
    for geom in tree.findall("worldbody//geom[@mesh]"):
        collidable = int(geom.get("contype", "1")) or int(geom.get("conaffinity", "1"))
        (physical if collidable else visual).add(geom.get("mesh"))
    visual.difference_update(physical)
    compiler = tree.find("compiler")
    meshdir = compiler.get("meshdir", compiler.get("assetdir", "")) if compiler is not None else ""
    directory = folder / meshdir
    seen = {}
    for mesh in tree.findall("asset/mesh[@file]"):
        source = directory / mesh.get("file")
        if mesh.get("name") not in visual or source.suffix.lower() != ".obj":
            continue
        if source not in seen:
            seen[source] = first_visual_shape(source, folder)
        if seen[source] is not None:
            mesh.set("file", os.path.relpath(seen[source], directory))


def _offset_drawing_origin(source, folder, distance):
    """Translate raw vertices and leave normals, faces, UVs and materials intact."""
    digest = hashlib.sha256((file_sha256(source) + distance.hex()).encode()).hexdigest()
    target = folder / ("motrix-wrist-" + digest + source.suffix.lower())
    if target.exists():
        return target
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        staged = Path(tmp) / target.name
        if target.suffix == ".obj":
            with source.open("rb") as src, staged.open("wb") as dst:
                for line in src:
                    match = _OBJ_Z.match(line)
                    if match:
                        z = format(float(match[2]) - distance, ".16g").encode()
                        line = line[:match.start(2)] + z + line[match.end(2):]
                    dst.write(line)
        else:
            # Binary STL stores one normal, three vertices and a uint16 per face.
            data = bytearray(source.read_bytes())
            count, = struct.unpack_from("<I", data, 80)
            if len(data) != 84 + 50 * count:
                raise ValueError(f"Invalid binary STL in RoboCasa scene: {source}")
            z = np.ndarray((count, 3), "<f4", buffer=data, offset=104, strides=(50, 12))
            z -= distance
            staged.write_bytes(data)
        os.replace(staged, target)
    return target


def preserve_wrist_visibility(tree, folder, near):
    """Keep movable surfaces visible up to the native per-pixel near plane."""
    moving = set()
    world = tree.find("worldbody")
    for body in world.iter("body"):
        if (body.find("joint") is not None or body.find("freejoint") is not None or
                body.find("camera[@name='robot0_eye_in_hand']") is not None):
            moving.update(g.get("mesh") for g in body.iter("geom") if g.get("group", "0") != "0")
    for geom in world.iter("geom"):
        if int(geom.get("contype", "1")) or int(geom.get("conaffinity", "1")):
            moving.discard(geom.get("mesh"))

    # MotrixSim 0.10.1 fades a whole draw near the camera based on its origin.
    # Move that origin outside the kitchen. MJCF subtracts refpos from each
    # vertex, so shifting both equally preserves the geometry in its link frame.
    mapping = tree.find("visual/map")
    extent = near / float(mapping.get("znear", ".01") if mapping is not None else ".01")
    compiler = tree.find("compiler")
    directory = folder / (compiler.get("meshdir", compiler.get("assetdir", "")) if compiler is not None else "")
    for mesh in tree.findall("asset/mesh[@file]"):
        source = directory / mesh.get("file")
        if mesh.get("name") not in moving or source.suffix.lower() not in (".obj", ".stl"):
            continue
        scale = np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
        quat = np.fromstring(mesh.get("refquat", "1 0 0 0"), sep=" ")
        axis_scale = np.linalg.norm(rotation(quat[[1, 2, 3, 0]])[2] * scale)
        distance = float(extent / axis_scale)
        target = _offset_drawing_origin(source, folder, distance)
        refpos = np.fromstring(mesh.get("refpos", "0 0 0"), sep=" ")
        refpos[2] -= distance
        mesh.set("refpos", " ".join(format(x, ".16g") for x in refpos))
        mesh.set("file", os.path.relpath(target, directory))
