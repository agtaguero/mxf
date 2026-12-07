"""Export OpenUSD asset references relative to the destination layer."""

import hashlib
import json
import os
from pathlib import Path
from urllib.parse import unquote, urlparse

from mxf.paths import ROOT


def export_stage(stage, destination):
    from pxr import UsdUtils

    layer = stage.Flatten(addSourceFileComment=False)
    missing = {}

    def relocate(asset):
        if asset.startswith("file:"):
            asset = unquote(urlparse(asset).path)
        if not Path(asset).is_absolute():
            return asset
        # Preserve paths inside USDZ packages, including nested package paths.
        outer, bracket, inner = asset.partition("[")
        path = Path(outer).resolve()
        if not path.is_relative_to(ROOT):
            if path.exists():
                raise ValueError(f"USD asset outside the checkout: {path.name}")
            # Some released USD materials name a texture absent from the release.
            # Keep that unresolved input visible without publishing the author's workstation path.
            token = hashlib.sha256(outer.encode()).hexdigest()[:16]
            relative = f"unresolved-assets/{token}/{path.name}"
            missing[relative] = "missing_in_source_scene"
            return relative + bracket + inner
        return os.path.relpath(path, destination.parent) + bracket + inner

    UsdUtils.ModifyAssetPaths(layer, relocate)
    if missing:
        destination.with_suffix(".unresolved.json").write_text(
            json.dumps(missing, indent=2, sort_keys=True) + "\n"
        )
    if not layer.Export(str(destination)):
        raise RuntimeError(f"Could not export USD stage {destination.name}")
