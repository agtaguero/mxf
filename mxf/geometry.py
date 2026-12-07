"""Quaternion rotations and aggregate inertial properties in a common frame."""
import numpy as np


def multiply(a, b):
    av, bv = a[:3], b[:3]
    return np.r_[a[3] * bv + b[3] * av + np.cross(av, bv), a[3] * b[3] - av @ bv]


def from_rotvec(v):
    angle = np.linalg.norm(v)
    return np.r_[v * (0.5 * np.sinc(angle / (2 * np.pi))), np.cos(angle / 2)]


def rotation(quat):
    x, y, z, w = quat / np.linalg.norm(quat)
    return np.array(
        (
            (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
            (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
            (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
        )
    )


def rigid_group_properties(parts):
    """Combine (mass, COM, centroidal inertia) in a common coordinate frame."""
    total = sum(mass for mass, _, _ in parts)
    if total <= 0:
        raise ValueError("A movable rigid group must have positive combined mass")
    center = sum(mass * point for mass, point, _ in parts) / total
    tensor = np.zeros((3, 3))
    for mass, point, inertia in parts:
        offset = point - center
        tensor += inertia + mass * ((offset @ offset) * np.eye(3) - np.outer(offset, offset))
    return total, center, tensor
