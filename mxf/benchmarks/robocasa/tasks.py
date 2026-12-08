"""Export placement regions and evaluate the selected RoboCasa task predicates."""

import numpy as np


DRAWER_TASKS = ("OpenDrawer", "CloseDrawer")
COFFEE_TASKS = ("CoffeeSetupMug", "StartCoffeeMachine", "PrepareCoffee")
PLACEMENT_TASKS = {
    "PickPlaceCounterToCabinet": {"inside": ("cab", 0.05, False)},
    "PickPlaceCounterToSink": {"inside": ("sink", 0.0, True)},
    "PickPlaceCounterToBlender": {"inside": ("blender", 0.01, False)},
    "PickPlaceCabinetToCounter": {"contacts": [("obj", "counter")]},
    "PickPlaceCounterToDrawer": {"inside": ("drawer", 0.05, False), "avoids": [("obj", "any_counter")]},
    "PickPlaceDrawerToCounter": {"contacts": [("obj", "any_counter")]},
    "PickPlaceCounterToMicrowave": {"contacts": [("obj", "container"), ("container", "microwave")]},
    "PickPlaceMicrowaveToCounter": {"receptacle": ("container", None)},
    "PickPlaceSinkToCounter": {"receptacle": ("container", None), "contacts": [("container", "counter")]},
    "PickPlaceToasterOvenToCounter": {"receptacle": ("container", None), "contacts": [("container", "counter")]},
    "PickPlaceCounterToStove": {"receptacle": ("container", 0.07)},
    "PickPlaceStoveToCounter": {"receptacle": ("container", 0.07)},
    "PickPlaceToasterToCounter": {"receptacle": ("plate", None)},
    "CoffeeServeMug": {"contacts": [("obj", "counter")]},
}
TASKS = (*DRAWER_TASKS, "NavigateKitchen", *PLACEMENT_TASKS, *COFFEE_TASKS)


def placement_spec(env, rule):
    from robocasa.models.fixtures import Counter

    objects = env.objects
    body_name = env.sim.model.body_id2name
    spec = {"body": body_name(env.obj_body_id["obj"])}
    contacts, avoids = rule.get("contacts", []), rule.get("avoids", [])
    if "inside" in rule:
        fixture, tolerance, center_only = rule["inside"]
        spec.update(
            regions=list(getattr(env, fixture).get_int_sites(relative=False).values()),
            bbox=(np.zeros((1, 3)) if center_only else
                  objects["obj"].get_bbox_points(trans=np.zeros(3), rot=[0, 0, 0, 1])),
            inside_tolerance=tolerance,
        )
    if "receptacle" in rule:
        label, radius = rule["receptacle"]
        if radius is None:
            radius = objects[label].horizontal_radius * 0.7
        spec["receptacle"] = {"label": label, "body": body_name(env.obj_body_id[label]), "radius": radius}
        contacts = [*contacts, ("obj", label)]
    groups = {}
    for label in {label for pair in (*contacts, *avoids) for label in pair}:
        if label == "any_counter":
            groups[label] = [
                geom for fixture in env.fixtures.values() if isinstance(fixture, Counter)
                for geom in fixture.contact_geoms
            ]
        else:
            value = objects[label] if label in objects else getattr(env, label)
            groups[label] = list(value.contact_geoms)
    spec.update(groups=groups, contacts=contacts, avoids=avoids)
    return spec


def placement_metrics(spec, eef, pose, touching):
    position, orientation = pose(spec["body"])
    distance = float(np.linalg.norm(eef - position))
    if spec.get("regions") is not None:
        points = np.asarray(spec["bbox"]) @ orientation.T + position
        tolerance = spec["inside_tolerance"]
        inside = False
        for region in spec["regions"]:
            origin, *vertices = np.asarray(region)
            axes = np.asarray(vertices) - origin
            coords = (points - origin) @ axes.T
            if np.all(coords >= -tolerance) and np.all(coords <= np.sum(axes**2, axis=1) + tolerance):
                inside = True
                break
    else:
        inside = True
    contacts = {f"{a}:{b}": touching(a, b) for a, b in (*spec["contacts"], *spec["avoids"])}
    aligned = True
    if receptacle := spec.get("receptacle"):
        target, _ = pose(receptacle["body"])
        aligned = float(np.linalg.norm(position[:2] - target[:2])) < receptacle["radius"]
    passed = (inside and aligned and distance > 0.25
              and all(contacts[f"{a}:{b}"] for a, b in spec["contacts"])
              and not any(contacts[f"{a}:{b}"] for a, b in spec["avoids"]))
    return passed, {
        "placement_constraints_met": bool(passed),
        "inside_fixture": inside if "regions" in spec else None,
        "receptacle_aligned": aligned if "receptacle" in spec else None,
        "contacts": contacts,
        "gripper_object_distance_m": distance,
    }


def export_task(env, task):
    model = env.sim.model

    def object_body():
        return model.body_id2name(env.obj_body_id["obj"])

    if task in DRAWER_TASKS:
        return {
            "drawer_joint": env.drawer.name + "_slidejoint",
            "drawer_travel": env.drawer.size[1] * 0.55,
            "drawer_handle": env.drawer.handle_name,
        }
    if task == "NavigateKitchen":
        return {
            "navigation_goal": {"position": env.target_pos, "yaw": float(env.target_ori[2])},
        }
    if task in PLACEMENT_TASKS:
        return {"placement": placement_spec(env, PLACEMENT_TASKS[task])}
    if task in COFFEE_TASKS:
        fixture = env.coffee_machine
        return {
            "coffee": {
                "buttons": [fixture.naming_prefix + name for name in fixture._start_button_names],
                "gripper_geoms": list(env.robots[0].gripper["right"].contact_geoms),
                "liquid_sites": fixture._coffee_liquid_site_names,
                "turned_on": fixture.get_state()["turned_on"],
                "pour_site": fixture.naming_prefix + "receptacle_place_site",
                "mug": object_body(),
            },
        }
    raise ValueError(f"Unsupported RoboCasa task {task}")


def navigation_metrics(goal, position, yaw):
    return {
        "target_distance_m": float(np.linalg.norm(np.asarray(goal["position"][:2]) - position[:2])),
        "target_heading_cosine": float(np.cos(goal["yaw"] - yaw)),
    }


def native_metrics(env, config):
    task = config["task"]
    sim = env.sim
    eef = sim.data.get_site_xpos(config["eef_site"])
    if task in DRAWER_TASKS:
        return {"drawer_fraction": float(env.drawer.get_door_state(env)["door"])}
    if task == "NavigateKitchen":
        from robosuite.utils import transform_utils

        yaw = transform_utils.mat2euler(sim.data.get_body_xmat("mobilebase0_base"))[2]
        return navigation_metrics(config["navigation_goal"], sim.data.get_body_xpos("mobilebase0_base"), yaw)
    if task in PLACEMENT_TASKS:
        def pose(name):
            return sim.data.get_body_xpos(name), sim.data.get_body_xmat(name)

        spec = config["placement"]
        _, metrics = placement_metrics(spec, eef, pose, lambda a, b: env.check_contact(
            spec["groups"][a], spec["groups"][b]
        ))
        return metrics

    coffee = config["coffee"]
    metrics = {
        "coffee_on": env.coffee_machine.get_state()["turned_on"],
        "min_gripper_button_distance_m": min(
            float(np.linalg.norm(eef - sim.data.get_geom_xpos(button))) for button in coffee["buttons"]
        ),
    }
    if task in {"CoffeeSetupMug", "PrepareCoffee"}:
        mug_position = sim.data.get_body_xpos(coffee["mug"])
        pour_position = sim.data.get_site_xpos(coffee["pour_site"])
        metrics.update(
            mug_at_dispenser=bool(env.coffee_machine.check_receptacle_placement_for_pouring(env, "obj")),
            gripper_object_distance_m=float(np.linalg.norm(eef - mug_position)),
            mug_height_over_dispenser_m=float(mug_position[2] - pour_position[2]),
        )
    return metrics


class MotrixTask:
    def __init__(self, env):
        self.env = env
        self.config = cfg = env.config
        self.name = cfg["task"]
        model = env.model
        if self.name == "NavigateKitchen":
            self.base_body = model.get_link("mobilebase0_base")
        if self.name in PLACEMENT_TASKS:
            self.placement = placement = cfg["placement"]
            if "cabinet_regions" in placement:
                self.placement = placement = {
                    **placement, "regions": placement["cabinet_regions"], "inside_tolerance": 0.05,
                    "groups": {}, "contacts": [], "avoids": [],
                }
            names = [placement["body"]]
            if "receptacle" in placement:
                names.append(placement["receptacle"]["body"])
            self.placement_bodies = {name: model.get_link(name) for name in names}
            self.placement_groups = {
                label: env.contact_indices(name for name in geoms if name in model.geom_names)
                for label, geoms in placement["groups"].items()
            }
            model.reports.contacting_geoms = True
        if self.name in COFFEE_TASKS:
            coffee = cfg["coffee"]
            self.buttons = [model.get_geom(name) for name in coffee["buttons"]]
            self.button_ids = env.contact_indices(coffee["buttons"])
            self.gripper_ids = env.contact_indices(coffee["gripper_geoms"])
            self.pour_site = model.get_site(coffee["pour_site"])
            self.mug = model.get_link(coffee["mug"])
            self.turned_on = coffee["turned_on"]
            model.reports.contacting_geoms = True

    def update(self):
        if self.name in COFFEE_TASKS and not self.turned_on:
            env = self.env
            contacts = env.model.get_contact_query(env.data)
            self.turned_on = any(
                self.gripper_ids.intersection(contacts.contacting_geoms(button))
                for button in self.button_ids
            )

    def score(self):
        from mxf.geometry import rotation

        env, cfg = self.env, self.config
        if self.name in DRAWER_TASKS:
            fraction = env.opening()
            success = fraction >= 0.95 if self.name == "OpenDrawer" else fraction <= 0.05
            return bool(success), {"drawer_fraction": fraction}
        if self.name == "NavigateKitchen":
            r = rotation(self.base_body.get_pose(env.data)[3:])
            yaw = np.arctan2(r[1, 0], r[0, 0])
            metrics = navigation_metrics(cfg["navigation_goal"], self.base_body.get_position(env.data), yaw)
            return metrics["target_distance_m"] <= 0.20 and metrics["target_heading_cosine"] >= 0.98, metrics
        eef = env.site.get_position(env.data)
        if self.name in PLACEMENT_TASKS:
            query = env.model.get_contact_query(env.data)

            def pose(name):
                body = self.placement_bodies[name].get_pose(env.data)
                return body[:3], rotation(body[3:])

            def touching(a, b):
                return any(
                    self.placement_groups[b].intersection(query.contacting_geoms(geom))
                    for geom in self.placement_groups[a]
                )

            return placement_metrics(self.placement, eef, pose, touching)
        button_distance = min(float(np.linalg.norm(eef - button.get_pose(env.data)[:3])) for button in self.buttons)
        metrics = {"coffee_on": self.turned_on, "min_gripper_button_distance_m": button_distance}
        success = self.turned_on and button_distance > 0.15
        if self.name in {"CoffeeSetupMug", "PrepareCoffee"}:
            mug_position = self.mug.get_position(env.data)
            pour_offset = mug_position - self.pour_site.get_position(env.data)
            distance = float(np.linalg.norm(eef - mug_position))
            aligned = float(np.linalg.norm(pour_offset[:2])) < 0.04 and abs(pour_offset[2]) < 0.10
            metrics.update(mug_at_dispenser=bool(aligned), gripper_object_distance_m=distance,
                           mug_height_over_dispenser_m=float(pour_offset[2]))
            placement_passed = aligned and distance > 0.25
            success = placement_passed if self.name == "CoffeeSetupMug" else success and placement_passed
        return bool(success), metrics
