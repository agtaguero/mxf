"""Bind the MDL glTF materials authored in the original RoboDojo USD stage."""

from contextlib import contextmanager
import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np


def unassigned_subset_name(names):
    key = "mxf_unassigned_faces"
    while key in names:
        key += "_"
    return key


@contextmanager
def complete_material_subsets():
    """Keep faces that inherit the parent material when an authored subset is inactive."""
    from pxr import Usd, UsdGeom, UsdShade, Vt
    from usd2msd.mesh_assets import MeshAssetMixin

    collect = MeshAssetMixin._collect_subset_materials
    original_visibility = MeshAssetMixin.check_visual
    generated = Usd.Stage.CreateInMemory()
    inherited_guides = set()

    def visible(converter, gprim):
        if gprim.ComputePurpose() == UsdGeom.Tokens.guide:
            if original_visibility(converter, gprim):
                inherited_guides.add(str(gprim.GetPath()))
            return False
        return original_visibility(converter, gprim)

    def with_inherited(converter, prim):
        groups = collect(converter, prim)
        if not groups:
            return groups
        face_count = len(UsdGeom.Mesh(prim).GetFaceVertexCountsAttr().Get())
        covered = np.zeros(face_count, dtype=bool)
        for _, subset, _ in groups:
            indices = np.asarray(subset.GetIndicesAttr().Get(), dtype=np.int32)
            if np.any(indices < 0) or np.any(indices >= face_count):
                raise ValueError(f"Material subset contains invalid faces on {prim.GetPath()}")
            covered[indices] = True
        missing = np.flatnonzero(~covered).astype(np.int32)
        if not len(missing):
            return groups
        name = unassigned_subset_name({k for k, _, _ in groups})
        key = hashlib.sha256(missing.astype("<i4", copy=False).tobytes()).hexdigest()
        subset = UsdGeom.Subset.Define(generated, "/faces_" + key)
        subset.CreateIndicesAttr().Set(Vt.IntArray.FromNumpy(missing))
        bound, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        shader = converter.get_shader(bound) if bound else None
        material = converter.gen_key(shader.GetPrim()) if shader else None
        if material:
            converter._record_material_sidedness(material, prim)
        return [*groups, (name, subset, material)]

    with patch.object(MeshAssetMixin, "_collect_subset_materials", with_inherited), patch.object(MeshAssetMixin, "check_visual", visible):
        yield inherited_guides


def guide_readback(world, guides):
    groups = {}
    def collect(geoms):
        for geom in geoms:
            if geom.name:
                groups[geom.name] = geom.visual.group
    def visit(link):
        collect(link.geoms)
        for child in link.children:
            visit(child)
    hierarchy = world.hierarchy
    collect(hierarchy.geoms)
    for body in hierarchy.bodies:
        visit(body.link)
    hidden = {}
    for path in sorted(guides):
        matching = {name: group for name, group in groups.items() if name == path or name.startswith(path + "/")}
        if any(group != 3 for group in matching.values()):
            raise ValueError(f"USD guide geometry is visible in the MotrixSim policy cameras: {path}")
        hidden[path] = sorted(matching)
    return {"schema": "mxf.robodojo.inherited-guide-visibility.v1", "hidden_geometry": hidden}


def native_guide_paths(stage):
    from pxr import Usd, UsdGeom

    paths = []
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Gprim):
            continue
        geom = UsdGeom.Gprim(prim)
        if (geom.ComputePurpose() == UsdGeom.Tokens.guide and geom.GetPurposeAttr().Get() != UsdGeom.Tokens.guide
                and geom.ComputeVisibility() != UsdGeom.Tokens.invisible):
            paths.append(str(prim.GetPath()))
    return sorted(paths)


def source_colors(stage, camera_mdls=None, ground_mdls=None):
    from pxr import Usd, UsdShade

    colors = {}
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdShade.Material):
            continue
        material = UsdShade.Material(prim)
        shader = material.ComputeSurfaceSource(UsdShade.Tokens.universalRenderContext)[0] or material.ComputeSurfaceSource("mdl")[0]
        if not shader:
            continue
        if camera_mdls is not None:
            from mxf.benchmarks.robodojo.mdl import BASE, preset
            key = preset(shader)
            if key:
                camera_mdls[str(prim.GetPath())] = BASE + key
        if ground_mdls is not None:
            from mxf.benchmarks.robodojo.mdl import GROUND_SOURCE, ground_source
            if ground_source(shader):
                ground_mdls[str(prim.GetPath())] = GROUND_SOURCE
        if shader.GetPrim().GetAttribute("info:mdl:sourceAsset:subIdentifier").Get() != "gltf_material":
            continue
        color, alpha = shader.GetInput("base_color_factor"), shader.GetInput("base_alpha")
        colors[str(prim.GetPath())] = [*(color.Get() if color and color.Get() is not None else (1., 1., 1.)),
                                       alpha.Get() if alpha and alpha.Get() is not None else 1.]
    return colors


@contextmanager
def gltf_materials(camera_mdls=None, directory=None, ground_mdls=None):
    from motrixsim import msd
    from pxr import UsdShade
    from usd2msd.common import linear_rgb_to_srgb
    from usd2msd.convert import Converter
    from usd2msd.material import ior2bevy_specular
    from usd2msd.msd_builder import build_layer, build_material, build_texture

    original = Converter.convert_material
    receipts = {}
    from mxf.benchmarks.robodojo.mdl import bind, bind_ground, cache_root, ground_source, preset
    directory = directory if directory is not None else cache_root()
    texture_roles = {
        "base_color_texture": ("Rgba", "Srgb"), "normal_texture": ("Normal", "Linear"),
        "metallic_roughness_texture": ("Orm", "Linear"), "occlusion_texture": ("Occlusion", "Linear"),
        "emissive_texture": ("Emissive", "Srgb"), "clearcoat_texture": ("Clearcoat", "Linear"),
        "clearcoat_roughness_texture": ("ClearcoatRoughness", "Linear"),
    }
    scalars = {"metallic_factor": ("metallic", 1.), "roughness_factor": ("roughness", 1.),
               "clearcoat_factor": ("clearcoat", 0.), "clearcoat_roughness_factor": ("clearcoat_roughness", 0.),
               "transmission_factor": ("transmission", 0.), "ior": ("ior", 1.5)}

    def convert(converter, prim):
        shader = converter.get_shader(UsdShade.Material(prim))
        if not shader:
            return original(converter, prim)
        if shader.GetPrim().GetAttribute("info:mdl:sourceAsset:subIdentifier").Get() != "gltf_material":
            if ground_mdls is not None and (source := ground_source(shader)):
                if bind_ground(converter, prim, shader, converter.gen_key(shader.GetPrim()), source, ground_mdls, directory):
                    return
            if camera_mdls is not None and (material := preset(shader)):
                if bind(converter, prim, shader, converter.gen_key(shader.GetPrim()), material, camera_mdls, directory):
                    return
            return original(converter, prim)
        key = converter.gen_key(shader.GetPrim())
        if key in converter._materials:
            if key in receipts:
                receipts[key]["prims"].append(str(prim.GetPath()))
            return
        inputs = {i.GetBaseName(): i for i in shader.GetInputs()}
        handled = set()

        def read(name, default):
            handled.add(name)
            return inputs[name].Get() if name in inputs and inputs[name].Get() is not None else default

        mat = build_material(key)
        rgb = np.asarray(read("base_color_factor", [1., 1., 1.]))
        alpha = float(read("base_alpha", 1.))
        mat.color = [*linear_rgb_to_srgb(rgb), alpha]
        mode, cutoff = int(read("alpha_mode", 0)), float(read("alpha_cutoff", .5))
        mat.alpha_mode = {0: msd.AlphaMode.opaque, 1: lambda: msd.AlphaMode.mask(cutoff), 2: msd.AlphaMode.blend}[mode]()
        for name, (field, default) in scalars.items():
            setattr(mat, field, float(read(name, default)))
        specular = float(read("specular_factor", 1.))
        if not 0. <= specular <= 1.:
            raise ValueError(f"Invalid glTF specular factor at {key}")
        mat.reflectance = ior2bevy_specular(mat.ior) * np.sqrt(specular)
        mat.emissive = [*linear_rgb_to_srgb(np.asarray(read("emissive_factor", [0., 0., 0.]))), 1.]
        mat.emissive_intensity = float(read("emissive_strength", 1.))
        mat.specular_color = [*linear_rgb_to_srgb(np.asarray(read("specular_color_factor", [1., 1., 1.]))), 1.]
        if key in converter._material_both_side_overrides:
            mat.both_side = converter._should_render_both_side(key, mat)
        layers, textures, unsupported, transforms = [], {}, [], {}
        for name, (role, space) in texture_roles.items():
            if name not in inputs:
                continue
            handled.add(name)
            source = inputs[name].GetConnectedSource()
            if not source:
                unsupported.append(name + "/unconnected")
                continue
            lookup = UsdShade.Shader(source[0].GetPrim())
            texture = lookup.GetInput("texture")
            asset = texture.Get() if texture else None
            if not asset or not asset.resolvedPath:
                raise ValueError(f"Missing glTF texture {key}/{name}: {asset}")
            def setting(field, default):
                attr = lookup.GetInput(field)
                return attr.Get() if attr and attr.Get() is not None else default

            if setting("tex_coord_index", 0) != 0:
                unsupported.append(name + "/tex_coord_index")
            transform = (tuple(setting("scale", (1., 1.))), tuple(setting("offset", (0., 0.))), float(setting("rotation", 0.)))
            transforms[name] = transform
            wrap = {10497: msd.TextureAddressMode.Repeat, 33071: msd.TextureAddressMode.Clamp, 33648: msd.TextureAddressMode.Mirror}
            s, t = int(setting("wrap_s", 10497)), int(setting("wrap_t", 10497))
            tex_key = f"{asset.resolvedPath}#{role}/{space}/{s}/{t}"
            tex = build_texture(Path(asset.resolvedPath), getattr(msd.ColorSpace, space), compress=False)
            tex.address_mode_u, tex.address_mode_v = wrap[s], wrap[t]
            converter._textures[tex_key] = tex
            layers.append(build_layer(tex_key, getattr(msd.MaterialRole, role)))
            textures[name] = {"role": role, "color_space": space, "source": asset.resolvedPath, "texture": tex_key}
        if transforms:
            scale, offset, angle = next(iter(transforms.values()))
            if len(set(transforms.values())) == 1 and angle == 0.:
                mat.tex_repeat, mat.tex_translation = list(scale), list(offset)
            else:
                unsupported.append("per_texture_transform")
        mat.layers = layers
        converter._materials[key] = mat
        receipts[key] = {"prims": [str(prim.GetPath())], "source_linear_rgba": [*rgb, alpha],
                         "dielectric_f0": ((mat.ior - 1) / (mat.ior + 1)) ** 2 * specular,
                         "textures": textures, "unverified_inputs": sorted((inputs.keys() - handled) | set(unsupported))}

    with patch.object(Converter, "convert_material", convert):
        yield receipts


def gltf_readback(world, records):
    from motrixsim import msd

    assets = world.assets
    materials, textures = assets.materials, assets.textures
    for name, spec in records.items():
        mat = materials[name]
        srgb = np.asarray(mat.color[:3])
        linear = np.where(srgb <= .04045, srgb / 12.92, ((srgb + .055) / 1.055) ** 2.4)
        actual = [*linear.tolist(), mat.color[3]]
        if not np.allclose(actual, spec["source_linear_rgba"], rtol=1e-5, atol=1e-6):
            raise ValueError(f"Different imported glTF base color at {name}")
        if not np.isclose((.4 * mat.reflectance) ** 2, spec["dielectric_f0"], rtol=1e-5, atol=1e-6):
            raise ValueError(f"Different imported glTF dielectric reflectance at {name}")
        spec["imported_linear_rgba"] = actual
        roles = {layer.texture_name: layer.role for layer in mat.layers}
        if len(roles) != len(spec["textures"]):
            raise ValueError(f"Different imported glTF texture inventory at {name}")
        for texture in spec["textures"].values():
            tex = textures[texture["texture"]]
            if (roles.get(texture["texture"]), tex.color_space, str(tex.source.value)) != (
                    getattr(msd.MaterialRole, texture["role"]), getattr(msd.ColorSpace, texture["color_space"]), texture["source"]):
                raise ValueError(f"Different imported glTF texture at {name}/{texture['texture']}")
    return {"schema": "mxf.robodojo.gltf-materials.v1", "materials": records}
