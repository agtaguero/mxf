"""Bind released NVIDIA camera presets and the baked RoboDojo Fineline ground."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from mxf.paths import ROOT
import re
import subprocess
import tempfile
from urllib.request import urlopen

import numpy as np

from mxf.records import file_sha256, write_json


BASE = "https://omniverse-content-production.s3.us-west-2.amazonaws.com/Materials/2023_1/Base/"
GROUND_MDL = "Wood_Tiles_Fineline.mdl"
GROUND_SOURCE = "60ca84bd62482b1f444f5fefab4ae74a2fa4e6b3304a08142accc50575d6be31"
# The input signature includes every released texture, the MDL SDK and its bake settings.
GROUND_BAKE = "698461730368a0f01dd7fa8a7b00d37cd841bac8d1b01c1216d63fc7524d3634"
GROUND_ROLES = {"base_color": "Rgba", "normal": "Normal", "roughness": "Roughness",
                "clearcoat_weight": "Clearcoat", "clearcoat_roughness": "ClearcoatRoughness"}
FILES = {
    "Metals/Aluminum_Anodized.mdl": "5469bfef01fbd8c4b1784ed90884a29d93eb68ce6f27a8ae61803411ea3fb713",
    "Metals/Aluminum_Anodized/Aluminum_Anodized_BaseColor.png": "d1d042502d7d94bca13cee10c63ab5b3801fb0a46e26d79169e13f5b9c7b5a31",
    "Metals/Aluminum_Anodized/Aluminum_Anodized_ORM.png": "768f2dbb4f702a9624b912b431efd1a6a8e0ff3e93744cf54f3866ef8f7986e9",
    "Metals/Aluminum_Anodized/Aluminum_Anodized_Normal.png": "6dc1cb1b23a9abd766188a85ccbad1a2639d0a9a334f284e359c6c5d4438608e",
    "Metals/Aluminum_Cast.mdl": "78c3edb2398c7a48618ebe011a9a9d09802e56e1af041ea7797b115f934bce53",
    "Metals/Aluminum_Cast/Aluminum_Cast_BaseColor.png": "03ab7494d37e1f6551a26894628c5fe03a65b4d85a09ed11337e184852a580b3",
    "Metals/Aluminum_Cast/Aluminum_Cast_ORM.png": "571eba5a99da444b681609a722a29914490c6dae45d230dac471a45875211a4c",
    "Metals/Aluminum_Cast/Aluminum_Cast_N.png": "812c0161ea14abc581cb35c47b33dc6005c089f8e82dca6cb4dd4832deb0556c",
    "Plastics/Plastic_ABS.mdl": "996caa235e62010e15fcf8c820ffdf502a3c276fc416d3f95298e325adf44616",
}


def cache_root(source=None):
    default = ROOT / "assets/materials/mdl"
    return Path(os.environ.get("MXF_ROBODOJO_MDL_CACHE", default)).resolve()


def prepare(directory):
    for key, expected in FILES.items():
        path = directory / key
        if path.is_file() and file_sha256(path) == expected:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            staged = Path(temp.name)
        try:
            with urlopen(BASE + key, timeout=45) as response, staged.open("wb") as dest:
                while chunk := response.read(128 * 1024):
                    dest.write(chunk)
                    if dest.tell() > 32 * 1024**2:
                        raise ValueError(f"Oversized NVIDIA material asset: {key}")
            if file_sha256(staged) != expected:
                raise ValueError(f"Changed NVIDIA material asset: {key}")
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)


def bake_ground(source, sdk, mdl_search, directory, resolution):
    """Bake the released Wood_Tiles_Fineline shader with NVIDIA's own compiler."""
    source, sdk, mdl_search = (p.resolve(strict=True) for p in (source, sdk, mdl_search))
    if source.name != GROUND_MDL or file_sha256(source) != GROUND_SOURCE:
        raise ValueError("Expected the released RoboDojo Fineline material")
    executable = "examples/mdl_sdk/distilling/distilling"
    binary = sdk / executable
    inputs = {p.name: file_sha256(p) for p in sorted(source.parent.iterdir()) if p.is_file()}
    recipe = {"inputs": inputs, "sdk": {f: file_sha256(sdk / f) for f in (
                  executable, "lib/libmdl_sdk.so", "lib/mdl_distiller.so", "lib/nv_openimageio.so")},
              "core_definitions": file_sha256(mdl_search / "nvidia/core_definitions.mdl"),
              "resolution": resolution, "samples": 4, "target": "ue4", "uv_range": [0, 1, 0, 1]}
    signature = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    parent = directory.resolve() / "baked"
    parent.mkdir(parents=True, exist_ok=True)
    final = parent / signature
    if final.is_dir():
        record = json.loads((final / "receipt.json").read_bytes())
        if record["recipe"] != recipe or any(file_sha256(final / k) != v for k, v in record["files"].items()):
            raise ValueError("Changed NVIDIA bake receipt or output texture")
        return final
    env = {**os.environ, "LD_LIBRARY_PATH": os.pathsep.join((str(sdk / "lib"), os.environ.get("LD_LIBRARY_PATH", "")))}
    with tempfile.TemporaryDirectory(dir=parent) as temp:
        work = Path(temp) / "output"
        work.mkdir()
        command = [str(binary), "--target", "ue4", "--baker_resource", "cpu", "--no_parallel",
                   "--samples", str(recipe["samples"]), "--resolution", str(resolution), "--mdl_path", str(mdl_search),
                   "--mdl_path", str(source.parent), "--output_dir", str(work), "::Wood_Tiles_Fineline::Wood_Tiles_Fineline"]
        log = parent / (signature + ".log")
        with log.open("wb") as stream:
            subprocess.run(command, cwd=work, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=240)
        files = {p.relative_to(work).as_posix(): file_sha256(p) for p in sorted(work.rglob("*")) if p.is_file()}
        if not any(p.endswith("-base_color.png") for p in files):
            raise ValueError(f"MDL SDK produced no baked base color. See {log}")
        constants = dict(re.findall(r"Parameter: '([a-z_]+)':[^\n]*?constant float ([-+0-9.eE]+)\.", log.read_text()))
        write_json(work / "receipt.json", {"recipe": recipe, "files": files, "constants": constants, "sha256": signature})
        try:
            work.rename(final)
        except FileExistsError:
            return bake_ground(source, sdk, mdl_search, directory, resolution)
    return final


def preset(shader):
    asset = shader.GetPrim().GetAttribute("info:mdl:sourceAsset").Get()
    uri = asset.path if asset else ""
    key = uri.removeprefix(BASE)
    if uri != BASE + key or key not in FILES or not key.endswith(".mdl"):
        return None
    return key


def ground_source(shader):
    prim = shader.GetPrim()
    if prim.GetAttribute("info:mdl:sourceAsset:subIdentifier").Get() != "Wood_Tiles_Fineline":
        return None
    asset = prim.GetAttribute("info:mdl:sourceAsset").Get()
    path = Path(asset.resolvedPath) if asset and asset.resolvedPath else None
    if path is None or path.name != GROUND_MDL or not path.is_file() or file_sha256(path) != GROUND_SOURCE:
        return None
    return path


def bind_ground(converter, prim, shader, name, source, receipts, directory):
    from motrixsim import msd
    from usd2msd.msd_builder import build_layer, build_material, build_texture

    if any(i.GetAttr().HasAuthoredValueOpinion() or i.GetConnectedSource() for i in shader.GetInputs()):
        return False
    work = ROOT / "resources/robodojo/materials/baked" / GROUND_BAKE
    if not (work / "receipt.json").is_file():
        return False
    if name in receipts:
        receipts[name]["prims"].append(str(prim.GetPath()))
        return True
    record = json.loads((work / "receipt.json").read_bytes())
    signature = hashlib.sha256(json.dumps(record["recipe"], sort_keys=True).encode()).hexdigest()
    if (signature != record["sha256"] or signature != GROUND_BAKE or record["constants"].get("opacity") != "1"
            or any(file_sha256(source.parent / p) != v for p, v in record["recipe"]["inputs"].items())):
        raise ValueError("The baked Fineline material differs from the released USD inputs")
    mat = build_material(name)
    mat.color, mat.roughness, mat.metallic = [1., 1., 1., 1.], 1., 0.
    mat.clearcoat, mat.clearcoat_roughness = 1., 1.
    if name in converter._material_both_side_overrides:
        mat.both_side = converter._should_render_both_side(name, mat)
    bound, layers = {}, []
    for channel, role in GROUND_ROLES.items():
        filename = f"{source.stem}-{channel}.png"
        path = work / filename
        if file_sha256(path) != record["files"][filename]:
            raise ValueError(f"Changed baked material channel {channel}")
        texture = f"fineline/{GROUND_BAKE}/{filename}"
        # NVIDIA's bake exports linear RGB16 PNG for every channel, including base color.
        converter._textures[texture] = build_texture(path, msd.ColorSpace.Linear, compress=False)
        layers.append(build_layer(texture, getattr(msd.MaterialRole, role)))
        bound[role] = {"key": texture, "sha256": record["files"][filename], "space": "Linear"}
    mat.layers = layers
    converter._materials[name] = mat
    receipts[name] = {"prims": [str(prim.GetPath())], "source_sha256": GROUND_SOURCE, "bake_sha256": signature,
                      "textures": bound, "unmapped_channels": ["clearcoat_normal", "specular"]}
    return True


def ground_readback(world, records):
    from motrixsim import msd
    for key, record in records.items():
        mat = world.assets.materials[key]
        measured = {layer.texture_name: layer.role for layer in mat.layers}
        if (set(measured) != {item["key"] for item in record["textures"].values()} or
                not np.allclose([*mat.color, mat.roughness, mat.metallic, mat.clearcoat, mat.clearcoat_roughness],
                                [1., 1., 1., 1., 1., 0., 1., 1.])):
            raise ValueError("Different material or texture slots on the target ground")
        for role, item in record["textures"].items():
            texture = world.assets.textures[item["key"]]
            if (measured[item["key"]] != getattr(msd.MaterialRole, role) or texture.color_space != msd.ColorSpace.Linear
                    or texture.source.variant != "file" or file_sha256(Path(texture.source.value)) != item["sha256"]):
                raise ValueError(f"Different target ground texture for {role}")
    return records


def bind(converter, prim, shader, name, material, receipt, directory):
    from motrixsim import msd
    from usd2msd.common import linear_rgb_to_srgb
    from usd2msd.mdl import parse_mdl
    from usd2msd.msd_builder import build_layer, build_material, build_texture

    path = directory / material
    if not path.is_file() or any(i.GetAttr().HasAuthoredValueOpinion() or i.GetConnectedSource() for i in shader.GetInputs()):
        return False
    if file_sha256(path) != FILES[material]:
        raise ValueError(f"Changed original camera material: {material}")
    if name in receipt:
        receipt[name]["prims"].append(str(prim.GetPath()))
        return True
    mdl = parse_mdl(path)
    if mdl is None or mdl.base != "OmniPBR":
        raise ValueError(f"Missing original OmniPBR preset: {material}")
    p = mdl.params
    mat = build_material(name)
    rgba = np.ones(3) if p["diffuse_texture"] else p["diffuse_color_constant"]
    rgb = rgba * p["diffuse_tint"]
    mat.color = [*linear_rgb_to_srgb(rgb), 1.]
    packed = bool(p["enable_ORM_texture"] and p["ORM_texture"])
    mat.metallic = 1. if packed else p["metallic_constant"]
    mat.roughness = 1. if packed else p["reflection_roughness_constant"]
    mat.reflectance = p["specular_level"]
    if name in converter._material_both_side_overrides:
        mat.both_side = converter._should_render_both_side(name, mat)
    layers, bindings = [], {}
    for field, role, space in (("diffuse_texture", "Rgba", "Srgb"), ("ORM_texture", "Orm", "Linear"),
                               ("normalmap_texture", "Normal", "Linear")):
        src = p[field]
        if src is None:
            continue
        relative = src.relative_to(directory).as_posix()
        if relative not in FILES or file_sha256(src) != FILES[relative]:
            raise ValueError(f"Missing or changed original camera texture: {relative}")
        key = BASE + relative
        converter._textures[key] = build_texture(src, getattr(msd.ColorSpace, space), compress=False)
        layers.append(build_layer(key, getattr(msd.MaterialRole, role)))
        bindings[role] = {"file": relative, "sha256": FILES[relative], "space": space}
    mat.layers = layers
    converter._materials[name] = mat
    receipt[name] = {"prims": [str(prim.GetPath())], "uri": BASE + material, "sha256": FILES[material],
                     "linear_rgb": rgb.tolist(), "roughness": mat.roughness, "metallic": mat.metallic, "textures": bindings}
    return True


def readback(world, records):
    from motrixsim import msd
    assets = world.assets
    for key, record in records.items():
        mat = assets.materials[key]
        rgb = np.asarray(mat.color[:3])
        actual = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
        if not np.allclose(actual, record["linear_rgb"], rtol=1e-5, atol=1e-6) or not np.allclose(
                [mat.roughness, mat.metallic], [record["roughness"], record["metallic"]]):
            raise ValueError(f"Different imported camera material: {key}")
        bindings = {layer.texture_name: layer.role for layer in mat.layers}
        if set(bindings) != {BASE + item["file"] for item in record["textures"].values()}:
            raise ValueError(f"Different camera material texture slots: {key}")
        for role, item in record["textures"].items():
            name = BASE + item["file"]
            texture = assets.textures[name]
            if (bindings[name] != getattr(msd.MaterialRole, role) or texture.color_space != getattr(msd.ColorSpace, item["space"])
                    or texture.source.variant != "file" or
                    file_sha256(Path(texture.source.value)) != item["sha256"]):
                raise ValueError(f"Different bound camera texture: {key}/{role}")
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=cache_root())
    parser.add_argument("--bake-ground", type=Path, help="Released Wood_Tiles_Fineline.mdl")
    parser.add_argument("--sdk", type=Path, default=ROOT / ".runtime/mdl-sdk")
    parser.add_argument("--mdl-search", type=Path, default=ROOT / ".runtime/envs/robodojo/lib/python3.11/site-packages/isaacsim/kit/mdl/core/mdl")
    parser.add_argument("--resolution", type=int, default=1024)
    args = parser.parse_args()
    if args.bake_ground:
        from mxf.runtime.memory import ensure_budget
        ensure_budget("assets")
        if not 32 <= args.resolution <= 4096:
            parser.error("Baking resolution must be in [32, 4096]")
        print(bake_ground(args.bake_ground, args.sdk, args.mdl_search, args.cache, args.resolution))
    else:
        prepare(args.cache)
        print(f"Verified {len(FILES)} original camera material files in {args.cache}")
