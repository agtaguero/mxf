"""Keep the surface normals of small cooked convexes by extending them into adjacent pieces."""

from functools import lru_cache
import hashlib

import numpy as np

from mxf.benchmarks.robodojo.convex_cover import TOLERANCE


def expanded_membership(hulls, tolerance):
    """Return the bit mask of original solids within a Euclidean distance of a point."""
    planes = np.zeros((len(hulls), max(len(h.equations) for h in hulls), 4))
    planes[:, :, 3] = -1.
    surfaces = []
    for i, hull in enumerate(hulls):
        faces = hull.points[hull.simplices]
        planes[i, :len(faces)] = hull.equations
        edges = np.roll(faces, -1, axis=1) - faces
        surfaces.append((faces, edges, np.sum(edges * edges, axis=2), hull.equations[:, :3]))

    @lru_cache(maxsize=65536)
    def membership(vertex):
        point = np.asarray(vertex)
        separation = (planes[:, :, :3] @ point + planes[:, :, 3]).max(axis=1)
        mask = 0
        for ix in np.flatnonzero(separation <= tolerance):
            i = int(ix)
            if separation[i] > 0:
                faces, edges, lengths, normals = surfaces[i]
                offsets = point - faces
                t = np.clip(np.sum(offsets * edges, axis=2) / lengths, 0., 1.)
                nearest_edge = np.linalg.norm(offsets - t[:, :, None] * edges, axis=2).min()
                signed = np.einsum("ij,ij->i", offsets[:, 0], normals)
                projected = offsets - signed[:, None, None] * normals[:, None, :]
                sides = np.einsum("ijk,ik->ij", np.cross(edges, projected), normals)
                inside_face = (sides.min(1) >= -1e-14) | (sides.max(1) <= 1e-14)
                if nearest_edge > tolerance and not np.any(inside_face & (abs(signed) <= tolerance)):
                    continue
            mask |= 1 << i
        return mask

    return planes, membership


def certified(vertices, faces, membership):
    # Each source solid plus a ball is convex. If it contains all four
    # vertices of a tetrahedron, it bounds the error everywhere inside it.
    center = vertices.mean(axis=0)
    todo = [(np.vstack((center, vertices[face])), 0) for face in faces]
    visits = 0
    while todo:
        tetra, depth = todo.pop()
        visits += 1
        if visits > 100000:
            return False
        a, b, c, d = (membership(tuple(point)) for point in tetra)
        if a & b & c & d:
            continue
        if not all((a, b, c, d)) or depth >= 36:
            return False
        edges = tetra[:, None] - tetra[None, :]
        i, j = np.unravel_index(np.sum(edges * edges, axis=2).argmax(), (4, 4))
        midpoint = (tetra[i] + tetra[j]) / 2
        left, right = tetra.copy(), tetra.copy()
        left[i] = right[j] = midpoint
        todo.extend(((left, depth + 1), (right, depth + 1)))
    return True


def interior_extensions(keys, arrays):
    """Generate solver-size convexes from the source vertices, retaining the original packet."""
    from scipy.spatial import ConvexHull, QhullError

    points = [arrays[key + "_v"].astype(float) for key in keys]
    try:
        hulls = [ConvexHull(v) for v in points]
    except QhullError:
        return {}
    centers = np.stack([v.mean(axis=0) for v in points])
    bound = TOLERANCE - 2e-6
    planes, membership = expanded_membership(hulls, bound)
    normals, bias = planes[:, :, :3].reshape(-1, 3).T, planes[:, :, 3].ravel()
    # A fixed set of interior probes screens broad gaps. The tetrahedron
    # certificate below independently bounds the entire volume, including edges.
    weights = np.random.default_rng(0).exponential(size=(140, 4))
    weights /= weights.sum(axis=1, keepdims=True)
    # The target cooker drops volumes at f32 epsilon in m³. Leave room for
    # its single-precision volume calculation when selecting a replacement.
    minimum_volume = 1.35e-7

    def near_source(samples):
        for chunk in np.array_split(samples, max(1, (len(samples) + 249) // 250)):
            separation = (chunk @ normals + bias).reshape(len(chunk), len(keys), -1)
            if separation.max(axis=2).min(axis=1).max() > .00014:
                return False
        return True

    def candidate(i):
        for j in np.argsort(np.linalg.norm(centers - centers[i], axis=1)):
            if j == i:
                continue
            for fraction in (0., .3, .65, 1.):
                vertices = np.unique(np.vstack((points[i], centers[j] + fraction * (points[j] - centers[j]))), axis=0)
                try:
                    hull = ConvexHull(vertices)
                except QhullError:
                    continue
                if hull.volume < minimum_volume:
                    continue
                triangles = vertices[hull.simplices]
                center = vertices[hull.vertices].mean(0)
                tetra = np.concatenate((np.broadcast_to(center, (len(triangles), 1, 3)), triangles), axis=1)
                midpoints = ((triangles + np.roll(triangles, 1, axis=1)) * .5).reshape(-1, 3)
                if (not near_source(np.vstack((vertices, triangles.mean(1), tetra.mean(1), midpoints))) or
                        not near_source((weights @ tetra).reshape(-1, 3))):
                    continue
                vertices = vertices.astype("<f4")
                faces = hull.simplices.astype("<u4")
                if not certified(vertices.astype(float), faces, membership):
                    continue
                a, b, c = vertices[faces].astype(float).transpose(1, 0, 2)
                flip = np.einsum("ij,ij->i", np.cross(b - a, c - a), hull.equations[:, :3]) < 0
                faces[flip] = faces[flip, ::-1]
                return vertices, faces
        return None

    result = {}
    for i, key in enumerate(keys):
        if hulls[i].volume >= minimum_volume:
            continue
        mesh = candidate(i)
        if mesh is not None:
            vertices, faces = mesh
            solver_key = hashlib.sha256(vertices.tobytes() + faces.tobytes()).hexdigest()
            arrays[solver_key + "_v"], arrays[solver_key + "_f"] = vertices, faces
            result[key] = {"mesh_sha256": solver_key, "max_outward_error_m": bound}
    return result
