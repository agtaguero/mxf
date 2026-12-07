"""Make a native MuJoCo scene movable with its mesh and texture inputs."""

import hashlib
import os
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET


def bundle_xml(xml, directory=None):
    tree = ET.fromstring(xml)
    compiler = tree.find("compiler")
    assetdir = compiler.get("assetdir", "") if compiler is not None else ""
    for element in tree.findall("asset/*"):
        kind = "texturedir" if element.tag == "texture" else "meshdir"
        base = compiler.get(kind, assetdir) if compiler is not None else assetdir
        for attr, value in list(element.attrib.items()):
            if attr != "file" and not (
                element.tag == "texture" and attr.startswith("file")
            ):
                continue
            file = (Path(base) / value).resolve(strict=True)
            token = hashlib.sha256(file.read_bytes()).hexdigest()
            local = Path("assets") / (token + file.suffix)
            if directory is not None:
                dest = directory / local
                dest.parent.mkdir(exist_ok=True)
                if not dest.exists():
                    try:
                        os.link(file, dest)
                    except OSError:
                        shutil.copyfile(file, dest)
            element.set(attr, local.as_posix())
    if compiler is not None:
        for field in ("assetdir", "meshdir", "texturedir"):
            compiler.attrib.pop(field, None)
    return ET.tostring(tree, encoding="unicode")
