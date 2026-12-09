"""Render the sink fixture's native water pressure and visibility."""

import math
import xml.etree.ElementTree as ET


def water_site_names(joints):
    return {name.removesuffix("handle_joint") + "water" for name in joints if name.endswith("handle_joint")}


class SinkWater:
    def __init__(self):
        self.state = {}
        self.groups = {}
        self.visible = {}

    def bind(self, tree, joints, coffee_group):
        used = {int(node.get("group", "0")) for tag in ("geom", "site") for node in tree.iter(tag)}
        available = iter(sorted(set(range(1, 8)) - used - {coffee_group}))
        names = water_site_names(joints)
        for parent in tree.iter("body"):
            for site in parent.findall("site"):
                name = site.get("name")
                if name not in names:
                    continue
                radius, height = map(float, site.attrib["size"].split()[:2])
                red, green, blue, alpha = site.attrib["rgba"].split()
                self.state[name] = {"alpha": float(alpha), "radius": radius}
                site.set("rgba", f"{red} {green} {blue} 0")
                # Saved MJCF contains the radius at reset, which can already be
                # the low-pressure radius. The source fixture uses low = 0.75 * high.
                variants = self.groups[name] = {}
                for size in (radius * .75, radius, radius / .75):
                    group = next(available, None)
                    if group is None:
                        raise ValueError(f"No render group available for kitchen water site {name}")
                    pose = {k: v for k, v in site.attrib.items() if k in ("pos", "quat", "fromto")}
                    ET.SubElement(parent, "geom", **pose, name=f"__mxf_water_{group}_{name}",
                                  type="cylinder", size=f"{size} {height}", rgba=f"{red} {green} {blue} 0.5",
                                  group=str(group), contype="0", conaffinity="0", mass="0")
                    variants[group] = size

    def show(self, renderer):
        for name, variants in self.groups.items():
            state = self.state[name]
            active = None
            if state["alpha"] > 0:
                active = next((g for g, size in variants.items()
                               if math.isclose(size, state["radius"], rel_tol=1e-5)), None)
                if active is None:
                    raise ValueError(f"Unsupported native water radius for {name}: {state['radius']}")
            if name not in self.visible or self.visible[name] != active:
                for group in variants:
                    renderer.opt.set_group_vis(group, group == active)
                self.visible[name] = active
