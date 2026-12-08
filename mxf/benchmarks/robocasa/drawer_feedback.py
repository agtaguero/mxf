"""OpenDrawer grasp-and-pull positive control using measured fixture and robot poses."""

from mxf.paths import ROOT

import argparse
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import numpy as np

from mxf.benchmarks.robocasa.evaluation import NativeDrawer, save_views
from mxf.records import write_json


def axis_angle(r):
    v = 0.5 * np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    sine = np.linalg.norm(v)
    angle = np.arctan2(sine, (np.trace(r) - 1) / 2)
    if sine < 1e-7 and angle > 3:
        return np.linalg.eigh((r + r.T) / 2)[1][:, -1] * angle
    return v * angle / max(sine, 1e-12)


def geometry(env, backend):
    c = env.config
    prefix = c["drawer_joint"].removesuffix("_slidejoint")
    rod = env.feedback_rod
    if backend == "mujoco":
        model, data = env.env.sim.model, env.env.sim.data
        handle = data.get_geom_xpos(rod).copy()
        fixture = data.get_body_xmat(prefix + "_main")
        site = data.get_site_xpos(c["eef_site"]).copy()
        site_rot = data.get_site_xmat(c["eef_site"]).copy()
        base = data.get_site_xpos(c["base_site"]).copy()
        origin = data.get_site_xmat(c["arm_base_site"]).copy()
        pairs = [
            (model.geom_id2name(k.geom1) or "", model.geom_id2name(k.geom2) or "")
            for k in data.contact[: data.ncon]
        ]
        tips = {
            finger
            for a, b in pairs
            for finger, bar in [(a, b), (b, a)]
            if "finger" in finger and "_door_handle_" in bar and bar.startswith(prefix)
        }
    else:
        from mxf.geometry import rotation

        m, data = env.model, env.data
        fixture = rotation(m.get_link(prefix + "_main").get_pose(data)[3:])
        handle = m.get_geom(rod).get_pose(data)[:3].copy()
        site, site_rot = env.site.get_position(data), env.site.get_rotation_mat(data)
        base, origin = env.base.get_position(data), env.origin.get_rotation_mat(data)
        pairs = getattr(getattr(env, "source_score", None), "last_contact_pairs", None)
        if pairs is None:
            query = m.get_contact_query(data)
            pairs = [(bar, env.contact_names[k]) for i, bar in enumerate(env.contact_names)
                     if isinstance(bar, str) and bar.startswith(prefix + "_door_handle_g") for k in query.contacting_geoms(i)]
        tips = {finger for a, b in pairs for finger, bar in ((a, b), (b, a))
                if isinstance(finger, str) and "finger" in finger and isinstance(bar, str) and bar.startswith(prefix + "_door_handle_")}
    return handle, -fixture[:, 1], site, site_rot, base, origin, sorted(tips)


def configure_handle_probe(env, backend, scene):
    prefix = env.config["drawer_joint"].removesuffix("_slidejoint") + "_door_handle_"
    bars = [
        g
        for g in ET.parse(scene / "scene.xml").iter("geom")
        if g.get("name", "").startswith(prefix)
        and g.get("type") in ("box", "cylinder")
        and g.get("group", "0") == "0"
        and g.get("contype", "1") != "0"
    ]
    env.feedback_rod = max(bars, key=lambda g: max(map(float, g.get("size").split()))).get("name")
    if backend == "motrixsim":
        env.model.reports.contacting_geoms = True


def run(env, args):
    from mxf.benchmarks.robocasa.io import CAMERAS
    import imageio.v2 as imageio

    stage = "align"
    ticks = 0
    timeline = []
    observations = env.initial
    configure_handle_probe(env, args.engine, args.scene)
    if args.engine == "motrixsim":
        write_json(args.output / "reset-checks.json", env.reset_checks)
    first_handle = geometry(env, args.engine)[0]
    initial_opening = env.opening()
    peak = initial_opening
    contact_steps = bilateral_steps = 0
    video = None
    if args.video:
        save_views(args.output, "initial", observations)
        video = imageio.get_writer(args.output / "episode.mp4", fps=20, codec="libx264", macro_block_size=1)
    try:
        with (args.output / "steps.jsonl").open("w") as trace:
            for step in range(1, env.config["horizon"] + 1):
                handle, outward, site, site_rot, base, origin, contacts = geometry(env, args.engine)
                contact_steps += int(bool(contacts))
                bilateral_steps += int(all(any(f"finger{i}" in n for n in contacts) for i in (1, 2)))
                inward = -outward
                up = np.array([0.0, 0.0, 1.0])
                lateral = np.cross(inward, up)
                forward = 0.91 * inward - 0.22 * lateral - 0.34 * up
                forward /= np.linalg.norm(forward)
                closing = up - (up @ forward) * forward
                closing /= np.linalg.norm(closing)
                desired_ori = np.column_stack((closing, np.cross(forward, closing), forward))
                a = np.zeros(12)
                ticks += 1
                if stage == "align":
                    base_target = first_handle + outward * 0.26 - lateral * 0.51
                    diff = base_target[:2] - base[:2]
                    world_velocity = np.where(
                        np.abs(diff) > 0.012, np.sign(diff) * np.clip(np.abs(diff) * 3 + 0.29, 0, 0.65), 0
                    )
                    a[7:9] = origin[:2, :2].T @ world_velocity
                    target, ori = site, site_rot
                    ready = np.linalg.norm(diff) < 0.025
                elif stage == "approach":
                    target, ori = handle + outward * 0.13 + up * 0.075, desired_ori
                    ready = (
                        np.linalg.norm(site - target) < 0.026
                        and np.linalg.norm(axis_angle(ori @ site_rot.T)) < 0.16
                    )
                elif stage == "insert":
                    target, ori = handle - outward * 0.001 - up * 0.013, desired_ori
                    ready = np.linalg.norm(site - target) < 0.010
                elif stage == "squeeze":
                    target, ori = handle - outward * 0.001 - up * 0.013, desired_ori
                    a[6] = 1.0
                    ready = ticks >= 15 and bool(contacts)
                else:
                    target, ori = handle + outward * 0.037 - up * 0.010, desired_ori
                    a[6] = 1.0
                    ready = False
                a[:3] = np.clip(origin.T @ (target - site) / 0.05, -0.9, 0.9)
                a[3:6] = np.clip(origin.T @ axis_angle(ori @ site_rot.T) / 0.5, -0.5, 0.5)
                observations, success, done = env.step(a)
                opening = env.opening()
                peak = max(opening, peak)
                row = {
                    "step": step,
                    "phase": stage,
                    "handle": handle.tolist(),
                    "eef": site.tolist(),
                    "base": base.tolist(),
                    "pos_error_m": float(np.linalg.norm(target - site)),
                    "orientation_error_rad": float(np.linalg.norm(axis_angle(ori @ site_rot.T))),
                    "finger_handle_contacts": contacts,
                    "action": a.tolist(),
                    "drawer_fraction": opening,
                    "success": success,
                }
                trace.write(json.dumps(row, allow_nan=False) + "\n")
                if video is not None:
                    video.append_data(np.concatenate([observations[n] for n in CAMERAS], axis=1))
                if success or done:
                    break
                if ready:
                    timeline.append({"phase": stage, "last_step": step})
                    stage = {
                        "align": "approach",
                        "approach": "insert",
                        "insert": "squeeze",
                        "squeeze": "pull",
                    }[stage]
                    ticks = 0
        if args.video:
            save_views(args.output, "final", observations)
        timeline.append({"phase": stage, "last_step": step})
        result = {
            "backend": args.engine,
            "controller": "fixture_pose_feedback",
            "seed": env.config["seed"],
            "steps": step,
            "success": success,
            "initial_opening": initial_opening,
            "max_opening": peak,
            "final_opening": opening,
            "handle_contact_steps": contact_steps,
            "bilateral_contact_steps": bilateral_steps,
            "phases": timeline,
            "state_sha256": env.config["initial_state_sha256"],
        }
        write_json(args.output / "result.json", result)
        print(json.dumps(result), flush=True)
    finally:
        if video is not None:
            video.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine", choices=["motrixsim", "mujoco"])
    p.add_argument("--scene", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--project-root", type=Path, default=ROOT)
    p.add_argument("--video", action="store_true")
    args = p.parse_args()
    sys.path.insert(0, str(args.project_root.resolve()))
    args.output.mkdir(parents=True, exist_ok=False)
    if args.engine == "motrixsim":
        from mxf.benchmarks.robocasa.motrix import MotrixDrawer

        env = MotrixDrawer(args.scene, cameras=args.video)
    else:
        # Recreate the same native randomization and verify its actual serialized reset.
        actual = args.output / "scene"
        actual.mkdir()
        reference = json.loads((args.scene / "scene.json").read_text())
        env = NativeDrawer(actual, reference["seed"])
    try:
        if args.engine == "mujoco" and any(
            env.config[k] != reference[k] for k in ("initial_state_sha256", "xml_sha256")
        ):
            raise RuntimeError("Native positive control received a different scene or reset")
        run(env, args)
    finally:
        env.close()


if __name__ == "__main__":
    main()
