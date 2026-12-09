"""Layout and object identities in the pinned RoboDojo Verified release."""

from pathlib import Path
import re



FIRST_VERIFIED = "87c83151bcd040c9d22dfeb81873321b60e4f477"
SOURCE = "a2bf7a7e640eea2d9df9e8d8b967c809d079ad13"
XPL = "e17e8b0934d193374a1aa16d90c9f0c64ca46d2e"
ASSETS = "7289160159f99f9a65d3dc56921b053e14676326"
PREVIOUS = "63fcc045f2e974902eb7800d29de48004cf86016"
INVENTORY = "09d0cfbc77b5883a2273a80332b960d59ec879fc1beca54c5da12a317cf7c152"
REPOSITORY = "RoboDojo-Benchmark/RoboDojo"
OLD_SOURCE = "f57e1633ffed59761bc8e568cfe7530c4b33381c"
LAYOUT = re.compile(r"Assets/Eval_Layout/RoboDojo/arx_x5/(\d+)/(.+)_(\d+)\.json$")
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


def missing_particle_feedback(layout_types):
    """The current policy adapter transports the rigid state of an exported layout."""
    return sorted(set(layout_types).intersection(("Garment", "Fluid")))


def instances(layout):
    for kind, groups in layout.items():
        if kind in {"Rigid", "Geometry", "Articulation", "Garment", "Fluid", "Dynamic"}:
            for group, items in groups.items():
                for item in items:
                    yield (kind, group, item.get("category_idx")), item


def object_asset(root, kind, category, index, instance):
    if type(index) is not int or Path(category).name != category:
        raise ValueError(f"Invalid layout object {kind}/{category}/{index}")
    group = "Clutter" if instance.get("type") == "cluttered" else kind
    directory = Path("Assets/Object/RoboDojo")
    packaged = directory / group / category / f"{index:05d}" / "object.usdz"
    if (root / packaged).is_file():
        return packaged
    return directory / kind / category / f"{index:05d}" / "object.usd"
