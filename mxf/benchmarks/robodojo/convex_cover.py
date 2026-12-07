"""Cover tiny PhysX convexes with solver primitives at a bounded surface error."""

from itertools import combinations, islice, product

import numpy as np


CORNERS = np.array(list(product((0, 1), repeat=3)), dtype=int)
EDGES = np.array([(i, j) for i, a in enumerate(CORNERS) for j, b in enumerate(CORNERS)
                  if j > i and np.count_nonzero(a != b) == 1])
TOLERANCE = .0005


def supporting_faces(points, triangles):
    # PhysX exports convex vertices and polygon loops. Fanning a rounded,
    # nonplanar polygon can introduce a face that cuts through its own solid.
    extent = np.ptp(points, axis=0).max()
    if not np.isfinite(extent) or extent <= 0:
        raise ValueError("Empty convex solid")
    p = (points - points.mean(axis=0)) / extent
    triangles = np.asarray(triangles, dtype=int)

    def planes(faces):
        a, b, c = p[faces].transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal, axis=1)
        keep = length > 1e-13
        normal = normal[keep] / length[keep, None]
        distances = normal @ p.T - (normal * a[keep]).sum(axis=1)[:, None]
        return normal, distances

    tol = 1e-10
    _, distances = planes(triangles)
    if len(distances) and np.all((distances.max(1) <= tol) | (distances.min(1) >= -tol)):
        return triangles

    # Enumerate supporting planes of this small cooked piece in bounded batches.
    # On coplanar facets, the 2-D convex boundary excludes interior and repeated vertices.
    facets, surface = set(), []
    triples = combinations(range(len(p)), 3)
    while batch := list(islice(triples, 128)):
        normal, distances = planes(np.asarray(batch))
        valid = (distances.max(1) <= tol) | (distances.min(1) >= -tol)
        for n, sides in zip(normal[valid], distances[valid], strict=True):
            facet = tuple(np.flatnonzero(abs(sides) <= tol))
            if facet in facets:
                continue
            facets.add(facet)
            uv = np.delete(p, np.argmax(abs(n)), axis=1)
            ordered = sorted(facet, key=lambda i: tuple(uv[i]))
            edges = []
            for sequence in (ordered, reversed(ordered)):
                edge = []
                for i in sequence:
                    while len(edge) >= 2:
                        u, v = uv[edge[-1]] - uv[edge[-2]], uv[i] - uv[edge[-2]]
                        if u[0] * v[1] - u[1] * v[0] > 1e-14:
                            break
                        edge.pop()
                    edge.append(i)
                edges.extend(edge[:-1])
            surface.extend((edges[0], a, b) for a, b in zip(edges[1:-1], edges[2:]))
    if len(surface) < 4:
        raise ValueError("Could not recover supporting faces of the native convex vertices")
    return np.asarray(surface, dtype=int)


class ConvexCover:
    def __init__(self, vertices, triangles):
        vertices = np.asarray(vertices, dtype=float)
        self.origin = vertices.mean(axis=0)
        _, _, rows = np.linalg.svd(vertices - self.origin, full_matrices=False)
        self.axes = rows.T
        if np.linalg.det(self.axes) < 0:
            self.axes[:, 2] *= -1
        self.vertices = (vertices - self.origin) @ self.axes
        triangles = supporting_faces(self.vertices, triangles)
        self.triangles = self.vertices[triangles]
        self.edges = np.unique(np.sort(triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
        a, b, c = self.triangles.transpose(1, 0, 2)
        normals = np.cross(b - a, c - a)
        valid = np.linalg.norm(normals, axis=1) > 1e-18
        self.triangles = self.triangles[valid]
        if len(self.triangles) < 4:
            raise ValueError("The native collision hull has fewer than four nondegenerate faces")
        a = a[valid]
        normals = normals[valid] / np.linalg.norm(normals[valid], axis=1)[:, None]
        normals[np.sum(normals * a, axis=1) < 0] *= -1
        self.normals, self.offsets = normals, (normals * a).sum(axis=1)
        self.source_edges = self.vertices[self.edges]

    def inside(self, points):
        return np.all(points @ self.normals.T <= self.offsets + 1e-12, axis=-1)

    def clipped_bounds(self, low, high):
        # A vertex of the intersection is a vertex of one solid or the
        # intersection of an edge of one solid with a face of the other.
        def in_box(points):
            return np.all((points >= low - 1e-12) & (points <= high + 1e-12), axis=1)

        corners = np.where(CORNERS, high, low)
        inside = [self.vertices[in_box(self.vertices)], corners[self.inside(corners)]]
        a, b = self.source_edges.transpose(1, 0, 2)
        delta = b - a
        for dim in range(3):
            moving = np.abs(delta[:, dim]) > 1e-15
            for boundary in (low[dim], high[dim]):
                t = (boundary - a[moving, dim]) / delta[moving, dim]
                crossings = a[moving] + delta[moving] * t[:, None]
                inside.append(crossings[(t >= 0) & (t <= 1) & in_box(crossings)])
        a, b = corners[EDGES].transpose(1, 0, 2)
        denom = (b - a) @ self.normals.T
        t = np.divide(self.offsets - a @ self.normals.T, denom, out=np.full_like(denom, -1.),
                      where=np.abs(denom) > 1e-15)
        edge, face = np.nonzero((t >= 0) & (t <= 1))
        points = a[edge] + (b - a)[edge] * t[edge, face, None]
        inside.append(points[self.inside(points)])
        points = np.concatenate(inside)
        if not len(points):
            return None
        return np.maximum(low, points.min(axis=0)), np.minimum(high, points.max(axis=0))

    def corner_error(self, low, high):
        corners = np.where(CORNERS, high, low)
        outside = corners[~self.inside(corners)]
        if not len(outside):
            return 0.
        # The maximum distance to a convex set on a box occurs at a corner.
        # The nearest point on a triangle is on its face or one of its edges.
        a, b = self.source_edges.transpose(1, 0, 2)
        edges = b - a
        offset = outside[:, None] - a
        t = np.clip(np.divide((offset * edges).sum(-1), (edges * edges).sum(-1),
                    out=np.zeros(offset.shape[:2]), where=(edges * edges).sum(-1) > 0), 0., 1.)
        distance = np.linalg.norm(offset - t[:, :, None] * edges, axis=2).min(axis=1)
        a, b, c = self.triangles.transpose(1, 0, 2)
        w = outside[:, None] - a
        normal = np.cross(b - a, c - a)
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        signed = (w * normal).sum(-1)
        projection = outside[:, None] - signed[:, :, None] * normal
        interior = np.ones(signed.shape, dtype=bool)
        for l, r in ((a, b), (b, c), (c, a)):
            interior &= (np.cross(r - l, projection - l) * normal).sum(-1) >= -1e-16
        face_distance = np.where(interior, np.abs(signed), np.inf).min(axis=1)
        return float(np.minimum(distance, face_distance).max())

    def boxes(self):
        result = []
        todo = [(self.vertices.min(axis=0), self.vertices.max(axis=0))]
        while todo:
            low, high = todo.pop()
            # Each clipped cell meets the solid. Its diagonal also bounds the
            # distance from any corner to the solid, including near a tangent face.
            diagonal = float(np.linalg.norm(high - low))
            error = min(diagonal, self.corner_error(low, high))
            if error <= TOLERANCE - 1e-7:
                result.append(((low + high) / 2, (high - low) / 2, error))
            else:
                axis = np.argmax(high - low)
                mid = (low[axis] + high[axis]) / 2
                left, right = high.copy(), low.copy()
                left[axis] = right[axis] = mid
                for interval in ((low, left), (right, high)):
                    clipped = self.clipped_bounds(*interval)
                    if clipped is not None and np.all(clipped[1] > clipped[0]):
                        todo.append(clipped)
            if len(result) + len(todo) > 4096:
                raise ValueError("A tiny native hull exceeds the bounded collision cover budget")
        return result
