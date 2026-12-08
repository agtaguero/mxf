"""Make a native MuJoCo scene movable with its mesh and texture inputs."""

import hashlib
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

from mxf.resources import file_digest


def asset_references(tree):
    for element in tree.findall("asset/*"):
        for attr, value in list(element.attrib.items()):
            if attr == "file" or (element.tag == "texture" and attr.startswith("file")):
                yield element, attr, value


def verify_bundle_assets(tree, directory):
    for local in {Path(value) for _, _, value in asset_references(tree)}:
        # Older, unbundled MJCFs contain original paths with no recorded digest.
        if local.parent == Path("assets") and len(local.stem) == 64:
            if file_digest(directory / local) != local.stem:
                raise ValueError(f"Bundled MJCF asset differs from its recorded digest: {local}")


def bundle_xml(xml, directory=None):
    tree = ET.fromstring(xml)
    compiler = tree.find("compiler")
    assetdir = compiler.get("assetdir", "") if compiler is not None else ""
    written = set()
    for element, attr, value in asset_references(tree):
        kind = "texturedir" if element.tag == "texture" else "meshdir"
        base = compiler.get(kind, assetdir) if compiler is not None else assetdir
        file = (Path(base) / value).resolve(strict=True)
        content = file.read_bytes()
        local = Path("assets") / (hashlib.sha256(content).hexdigest() + file.suffix)
        if directory is not None and local not in written:
            dest = directory / local
            dest.parent.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
                staged = Path(temp) / dest.name
                staged.write_bytes(content)
                staged.replace(dest)
            written.add(local)
        element.set(attr, local.as_posix())
    if compiler is not None:
        for field in ("assetdir", "meshdir", "texturedir"):
            compiler.attrib.pop(field, None)
    return ET.tostring(tree, encoding="unicode")
