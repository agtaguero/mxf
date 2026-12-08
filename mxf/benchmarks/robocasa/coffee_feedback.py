"""Press a RoboCasa coffee button and withdraw using measured contact and tool poses."""

import argparse
import json
import xml.etree.ElementTree as ET

import numpy as np

from mxf.benchmarks.robocasa.drawer_feedback import axis_angle
from mxf.benchmarks.robocasa.kitchen_feedback import case_arguments, environment, prepare
from mxf.records import write_json
from mxf.benchmarks.robocasa.evaluation import save_views


def pose_readers(env, backend):
    spec = env.config
    if backend == "mujoco":
        sim = env.env.sim

        def geom(name):
            return sim.data.get_geom_xpos(name).copy(), sim.data.get_geom_xmat(name).copy()

        def tool():
            return (
                sim.data.get_site_xpos(spec["eef_site"]).copy(),
                sim.data.get_site_xmat(spec["eef_site"]).copy(),
                sim.data.get_site_xmat(spec["arm_base_site"]).copy(),
            )

        def contacts(name):
            data, model = sim.data, sim.model
            button = model.geom_name2id(name)
            neighbors = {c.geom2 if c.geom1 == button else c.geom1
                         for c in data.contact[:data.ncon] if button in (c.geom1, c.geom2)}
            return {model.geom_id2name(index) for index in neighbors}

        return geom, tool, contacts

    from mxf.geometry import rotation

    def geom(name):
        pose = env.model.get_geom(name).get_pose(env.data)
        return pose[:3], rotation(pose[3:])

    def tool():
        return env.site.get_position(env.data), env.site.get_rotation_mat(env.data), env.origin.get_rotation_mat(env.data)

    def contacts(name):
        query = env.model.get_contact_query(env.data)
        return {env.contact_names[i] for part in env.contact_indices([name]) for i in query.contacting_geoms(part)}

    return geom, tool, contacts


def run(env, args):
    import imageio.v2 as imageio
    from mxf.benchmarks.robocasa.io import CAMERAS

    geom, tool, contacts = pose_readers(env, args.engine)
    cfg = env.config
    spec = cfg["coffee"]
    scene = args.scene if args.engine == "motrixsim" else args.output / "scene"
    geom_xml = {g.get("name"): g for g in ET.parse(scene / "scene.xml").iter("geom")}
    axes = {name: int(np.argmin([float(s) for s in geom_xml[name].get("size").split()]))
            for name in spec["buttons"]}
    initial_eef = tool()[0].copy()
    fingers = set(spec["gripper_geoms"])
    obs = env.initial
    writer = None
    if args.video:
        save_views(args.output, "initial", obs)
        writer = imageio.get_writer(args.output / "episode.mp4", fps=cfg["control_hz"],
                                    codec="libx264", macro_block_size=1)
    phase, phase_start, contact_steps = "approach", 1, 0
    button = min(axes, key=lambda name: np.linalg.norm(geom(name)[0] - initial_eef))
    try:
        with (args.output / "steps.jsonl").open("x") as trace:
            for step in range(1, cfg["horizon"] + 1):
                center, button_rot = geom(button)
                outward = button_rot[:, axes[button]]
                if outward @ (initial_eef - center) < 0:
                    outward = -outward
                forward = -outward
                reference = np.eye(3)[int(np.argmin(np.abs(forward)))]
                closing = reference - (reference @ forward) * forward
                closing /= np.linalg.norm(closing)
                desired = np.column_stack((closing, np.cross(forward, closing), forward))
                eef, orient, origin = tool()
                angle = axis_angle(desired @ orient.T)
                if phase == "approach":
                    target = center + outward * 0.09
                elif phase == "press":
                    travel = min(0.12, 0.002 * (step - phase_start))
                    target = center + outward * (0.09 - travel)
                else:
                    target = initial_eef
                action = np.zeros(12)
                action[:3] = np.clip(origin.T @ (target - eef) / 0.05, -0.8, 0.8)
                action[3:6] = np.clip(origin.T @ angle / 0.5, -0.5, 0.5)
                action[6] = 1
                obs, passed, done = env.step(action)
                metrics = env.measurements()
                touching = sorted(fingers.intersection(contacts(button)))
                contact_steps += bool(touching)
                trace.write(json.dumps({
                    "step": step, "phase": phase, "button": button, "button_center": center.tolist(),
                    "eef": eef.tolist(), "target": target.tolist(), "rotation_error_rad": float(np.linalg.norm(angle)),
                    "action": action.tolist(), "button_contacts": touching, "success": passed, **metrics,
                }, allow_nan=False) + "\n")
                if writer is not None:
                    writer.append_data(np.concatenate([obs[name] for name in CAMERAS], axis=1))
                if passed or done:
                    break
                if metrics["coffee_on"]:
                    phase = "withdraw"
                elif phase == "approach" and np.linalg.norm(eef - target) < 0.05 and np.linalg.norm(angle) < 0.24:
                    phase, phase_start = "press", step + 1
    finally:
        if writer is not None:
            writer.close()
    if args.video:
        save_views(args.output, "final", obs)
    write_json(args.output / "result.json", {
        "task": cfg["task"], "split": cfg["split"], "seed": cfg["seed"], "backend": args.engine,
        "mode": "physical_feedback", "steps": step, "first_success_at": step if passed else None,
        "end_reason": "success" if passed else "horizon", "success": passed, "button": button,
        "contact_steps": contact_steps, "final_measurements": metrics,
        "xml_sha256": cfg["xml_sha256"], "initial_state_sha256": cfg["initial_state_sha256"],
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    case_arguments(parser)
    args = parser.parse_args()
    prepare(parser, args)
    env = environment(args, "StartCoffeeMachine")
    try:
        run(env, args)
    finally:
        env.close()
