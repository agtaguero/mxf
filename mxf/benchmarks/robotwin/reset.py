"""Compare the first physics records from independently sampled RoboTwin scenes."""
from math import hypot, isclose, isfinite


def check_vector(left, right, label):
    if len(left) != len(right) or not all(
        isfinite(a) and isfinite(b) and isclose(a, b, abs_tol=1e-5, rel_tol=1e-7) for a, b in zip(left, right)
    ):
        raise ValueError(f"RoboTwin reset differs in {label}")


def check_reset(left, right):
    if left["step"] != 0 or right["step"] != 0:
        raise ValueError("RoboTwin recording has no initial state")
    if left["actors"].keys() != right["actors"].keys():
        raise ValueError("RoboTwin reset records different scene actors")
    for field in ("joint_position", "joint_velocity", "position_targets", "velocity_targets", "gripper_commands"):
        if field not in left or field not in right:
            raise ValueError(f"Missing RoboTwin reset field {field}")
        width = 2 if field == "gripper_commands" else len(left["joint_position"])
        if len(left[field]) != width:
            raise ValueError(f"Invalid RoboTwin reset width for {field}")
        check_vector(left[field], right[field], field)
    for name, pose in left["actors"].items():
        other = right["actors"][name]
        if len(pose) != 7 or len(other) != 7:
            raise ValueError(f"Invalid RoboTwin reset pose for {name}")
        check_vector(pose[:3], other[:3], name)
        q, r = pose[3:], other[3:]
        if not all(isclose(hypot(*v), 1., abs_tol=1e-5) for v in (q, r)):
            raise ValueError(f"Invalid RoboTwin reset quaternion for {name}")
        # q and -q encode the same orientation, including half-turns with w=0.
        if sum(a * b for a, b in zip(q, r)) < 0:
            r = [-x for x in r]
        check_vector(q, r, name)

    # Older rigid-only recordings already describe all their scene actors.
    expected = {name for name in left["actors"] if name.startswith("art_")}
    a, b = left.get("articulations", {}), right.get("articulations", {})
    if a.keys() != expected or b.keys() != expected:
        raise ValueError("Missing RoboTwin articulation reset state")
    for name in expected:
        if a[name]["joint_order"] != b[name]["joint_order"]:
            raise ValueError(f"RoboTwin reset joint order differs for {name}")
        for field in ("qpos", "qvel"):
            check_vector(a[name][field], b[name][field], f"{name} {field}")
    # A legacy pose alone cannot establish that the body was at rest.
    for row in (left, right):
        if row.get("actor_velocities", {}).keys() != row["actors"].keys():
            raise ValueError("Missing RoboTwin actor velocity at reset")
    for name in left["actors"]:
        v, w = (row["actor_velocities"][name] for row in (left, right))
        if len(v) != 6 or len(w) != 6:
            raise ValueError(f"Invalid RoboTwin actor velocity for {name}")
        check_vector(v, w, f"{name} velocity")
