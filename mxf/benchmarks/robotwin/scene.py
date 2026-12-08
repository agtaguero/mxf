"""Import the sampled SAPIEN scene and step it in MotrixSim."""
import hashlib
import json
from pathlib import Path
import tempfile
import numpy as np


def xyzw(q):
    return np.asarray(q)[[1, 2, 3, 0]]


def render_only_components(scene):
    from sapien import physx, render

    for entity in scene.entities:
        if entity.find_component_by_type(physx.PhysxRigidBaseComponent) is not None:
            continue
        for index, component in enumerate(entity.components):
            if isinstance(component, render.RenderBodyComponent) and component.visibility > 0 and component.render_shapes:
                yield f"visual_entity_{entity.per_scene_id}_{index}_{entity.name}", component


def inertia(component):
    from motrixsim import msd

    value = msd.Inertia()
    value.mass = component.mass
    value.pos = component.cmass_local_pose.p
    value.orientation = xyzw(component.cmass_local_pose.q)
    value.diag_inertia = component.inertia
    return value


class RigidScene:
    """Translate settled SAPIEN geometry, inertia, cameras and robot drive targets."""

    def __init__(self, env, embodiment, output, cameras, contact_actor=None):
        import motrixsim as mx
        from sapien import physx
        from mxf.benchmarks.robotwin.aloha import Aloha

        self.scene = env.scene
        self.robot = env.robot.left_entity
        self.robot_links = {link.name: link for link in self.robot.get_links()}
        native_fingers = env.robot.left_gripper + env.robot.right_gripper
        self.finger_joints = {joint.name for joint, _, _ in native_fingers}
        self.finger_geometry_names = set()
        self.finger_links = set()
        self.native_drives = {joint.name: joint for joint in self.robot.get_active_joints()}
        from mxf.benchmarks.robotwin.surfaces import ContactMaterials, small_convex_rejections
        self.surface_materials = ContactMaterials()
        self.collision_covers = {}
        self.native_collision_signatures = {}
        self.collision_links = {}
        self.collision_owners = {}
        self.contact_actor = contact_actor
        self.point_sensors = []
        self.actors = {}
        self.articulations = {}
        self.articulation_joints = {}
        self.articulation_drives = {}
        self.texture_sources = {}
        self.embedded_textures = []
        self.texture_without_uv = set()
        for entity in self.scene.get_all_actors():
            rigid = entity.find_component_by_type(physx.PhysxRigidBaseComponent)
            if rigid is not None:
                self.actors[f"scene_{len(self.actors)}_{entity.name}"] = (entity, rigid)
        for art in self.scene.get_all_articulations():
            links = art.get_links()
            if links[0].entity == self.robot.get_links()[0].entity:
                continue
            name = f"scene_{len(self.actors) + len(self.articulations)}_{art.name}"
            self.articulations[name] = art
        components = [*self.robot_links.values(), *(body for _, body in self.actors.values())]
        components.extend(link for art in self.articulations.values() for link in art.get_links())
        self.rejected_convexes = small_convex_rejections(components)
        self.dynamic = {}
        self.cameras = cameras
        self.output = output
        self.aloha = Aloha(embodiment, output, configure_world=self.configure)
        self.model, self.data = self.aloha.model, self.aloha.data
        self.surface_readback = self.surface_materials.readback(self.aloha.world, self.model)
        self.joints = {joint.name: self.model.get_joint(joint.name) for joint in self.robot.get_active_joints()}
        self.active_names = tuple(self.joints)
        self.actuators = {name: self.model.get_actuator(self.aloha.bindings[name]) for name in self.joints}
        self.surface_readback["robot_drives"] = self.compiled_robot_drives()
        self.surface_readback["native_collision_sha256"] = hashlib.sha256(
            json.dumps(self.native_collision_signatures, sort_keys=True).encode()).hexdigest()
        self.surface_readback["sha256"] = hashlib.sha256(json.dumps(
            [self.surface_readback["sha256"], self.surface_readback["native_collision_sha256"],
             self.surface_readback["robot_drives"]], sort_keys=True).encode()).hexdigest()
        self.arm_bias = [
            (chain, [joint.name for joint in joints])
            for chain, joints in zip(
                self.aloha.chains, (env.robot.left_arm_joints, env.robot.right_arm_joints), strict=True
            )
        ]
        pos, vel = self.data.dof_pos.copy(), self.data.dof_vel.copy()
        for joint, q, dq in zip(self.joints.values(), self.robot.get_qpos(), self.robot.get_qvel(), strict=True):
            pos[joint.dof_pos_index], vel[joint.dof_vel_index] = q, dq
        for name, art in self.articulations.items():
            for joint, q, dq in zip(self.articulation_joints[name], art.get_qpos(), art.get_qvel(), strict=True):
                binding = self.model.get_joint(joint)
                pos[binding.dof_pos_index], vel[binding.dof_vel_index] = q, dq
        bases = {base.name: base for base in self.model.floating_bases}
        if set(bases) != set(self.dynamic):
            raise ValueError("Native and MotrixSim free body sets differ")
        for name, (entity, _) in self.dynamic.items():
            base = bases[name]
            pose = entity.pose
            pos[base.dof_pos_indices] = np.r_[pose.p, xyzw(pose.q)]
        self.data.reset(self.model, pos, vel, forward_kinematic=True)
        self.free_bases = {entity.per_scene_id: bases[name] for name, (entity, _) in self.dynamic.items()}
        for name, (entity, rigid) in self.dynamic.items():
            base = bases[name]
            frame = entity.pose.to_transformation_matrix()[:3, :3]
            # PhysX measures linear velocity at the COM, Motrix at the free-joint origin.
            base.set_global_linear_velocity(self.data, rigid.linear_velocity -
                                            np.cross(rigid.angular_velocity, frame @ rigid.cmass_local_pose.p))
            base.set_local_angular_velocity(self.data, frame.T @ rigid.angular_velocity)
        self.model.forward_kinematic(self.data)
        self.reset_free_bodies = {}
        for name, (entity, rigid) in self.dynamic.items():
            pose = self.model.get_link(name).get_pose(self.data)
            distance = float(np.linalg.norm(pose[:3] - entity.pose.p))
            rotation_dot = abs(float(pose[3:] @ xyzw(entity.pose.q)))
            if distance > 1e-5 or rotation_dot < 1 - 1e-5:
                raise ValueError(f"Imported free body {name} differs from its sampled pose")
            speed = self.actor_velocity(rigid)
            error = np.abs(speed - np.r_[rigid.linear_velocity, rigid.angular_velocity])
            if not np.all(error <= 1e-5):
                raise ValueError(f"Imported free body {name} differs from its sampled velocity")
            self.reset_free_bodies[name] = {"position_m": distance, "rotation_dot": rotation_dot,
                                            "linear_velocity_error_m_s": float(max(error[:3])),
                                            "angular_velocity_error_rad_s": float(max(error[3:]))}
        for name, art in self.articulations.items():
            for link in art.get_links():
                geom_link = name if link.is_root else f"{name}_{link.name}"
                world_pose = self.model.get_link(geom_link).get_pose(self.data)
                np.testing.assert_allclose(world_pose[:3], link.entity.pose.p, atol=1e-5, err_msg=geom_link)
                if abs(float(world_pose[3:] @ xyzw(link.entity.pose.q))) < 1 - 1e-5:
                    raise ValueError(f"Imported articulation rotation differs for {geom_link}")
        self.finger_geoms = {
            name: self.model.get_geom(name).index
            for name in self.finger_geometry_names
        }
        self.actor_geoms = {
            name: {geom.index for link in links for geom in self.model.get_link(link).geoms}
            for name, links in self.collision_links.items()
        }
        from mxf.benchmarks.robotwin.rendering import SceneCameras

        self.camera_models = {cam.name: cam for cam in self.model.cameras if cam.name in cameras}
        self.rgb = SceneCameras(self.model, self.data, cameras)
        self.relit = None
        # The SDK populates the bias-force cache on a dynamics step. Prime a
        # separate state after restoring the entire sampled scene and keep the
        # episode state untouched until its first commanded tick.
        self.bias_data = mx.SceneData(self.model)
        self.bias_data.reset(self.model, self.data.dof_pos.copy(), self.data.dof_vel.copy(), forward_kinematic=True)
        self.model.step(self.bias_data)

    def configure(self, world):
        from motrixsim import msd
        from sapien import physx

        hierarchy = world.hierarchy
        self.assets = world.assets
        self.meshes, self.materials = self.assets.meshes, self.assets.materials
        self.textures = self.assets.textures
        body, = hierarchy.bodies
        root = body.link
        robot_pose = self.robot.get_root_pose()
        root.local_translation, root.local_rotation = robot_pose.p, xyzw(robot_pose.q)
        self.configure_robot_links(root)
        body.link = root
        bodies = [body]
        for name, (entity, rigid) in self.actors.items():
            link = self.actor_link(entity, rigid, name)
            link.local_translation, link.local_rotation = entity.pose.p, xyzw(entity.pose.q)
            body = msd.Body()
            if isinstance(rigid, physx.PhysxRigidDynamicComponent) and rigid.kinematic:
                raise ValueError(f"Unsupported kinematic scene actor {name}")
            if isinstance(rigid, (physx.PhysxRigidDynamicComponent, physx.PhysxArticulationLinkComponent)):
                link.inertial = inertia(rigid)
                free = msd.FreeJoint()
                free.name = name
                body.free = free
                self.dynamic[name] = (entity, rigid)
            body.link = link
            bodies.append(body)
        actuators = world.actuators
        self.configure_robot_actuators(actuators)
        for name, art in self.articulations.items():
            bodies.append(self.articulation(art, name, actuators))
        bodies.extend(self.fixed_visual_bodies())
        world.actuators = actuators
        hierarchy.bodies = bodies
        hierarchy.cameras = [self.camera(self.cameras["head_camera"], "head_camera")]
        world.hierarchy = hierarchy
        self.configure_contact_sensors(world)
        self.surface_materials.configure_pairs(world)
        self.assets.meshes, self.assets.materials = self.meshes, self.materials
        self.assets.textures = self.textures
        world.assets = self.assets
        visual = world.visual
        ambient = visual.ambient_light
        ambient.brightness *= 2
        visual.ambient_light = ambient
        visual.disable_near_clip = True
        world.visual = visual
        self.apply_lighting(world)
        options = world.simulate_option
        options.timestep = self.scene.get_timestep()
        world.simulate_option = options

    def configure_contact_sensors(self, world):
        from motrixsim import msd

        if self.contact_actor is None:
            return
        sensors = world.sensors
        contacts = sensors.contact
        for actor in sorted(self.collision_links.get(self.contact_actor, ())):
            for finger in sorted(self.finger_links):
                sensor = msd.ContactSensor()
                sensor.name = f"finger_actor_contact_{len(self.point_sensors)}"
                sensor.match_ = msd.ContactMatch.link_pair(actor, finger)
                sensor.max_num = 64
                sensor.reduce = msd.ContactSensorReduce.None_
                report = msd.ContactSensorReport()
                report.found, report.pos = True, True
                report.force = report.torque = report.dist = report.normal = report.tangent = False
                sensor.report = report
                contacts.append(sensor)
                self.point_sensors.append(sensor.name)
        sensors.contact = contacts
        world.sensors = sensors

    def convert_lights(self):
        from motrixsim import msd
        from sapien import render

        lights = []
        for native in self.scene.render_system.get_lights():
            pose = native.global_pose
            light = msd.Light()
            light.name = f"sapien_light_{len(lights)}"
            light.position = pose.p
            light.color = list(native.color)
            light.cast_shadows = bool(native.shadow)
            if isinstance(native, render.RenderDirectionalLightComponent):
                desc = msd.DirectionalLightDesc()
                desc.illuminance = 2400
                light.direction = pose.to_transformation_matrix()[:3, 0].copy()
                light.type_ = msd.LightType.directional(desc)
            elif isinstance(native, render.RenderPointLightComponent):
                desc = msd.PointLightDesc()
                desc.intensity = 400
                light.type_ = msd.LightType.point(desc)
            else:
                raise ValueError(f"Unsupported RoboTwin light {type(native).__name__}")
            lights.append(light)
        return lights

    def apply_lighting(self, world):
        self.lights = self.convert_lights()
        hierarchy = world.hierarchy
        hierarchy.lights = self.lights
        world.hierarchy = hierarchy
        visual = world.visual
        ambient = visual.ambient_light
        ambient.color = list(self.scene.ambient_light)
        visual.ambient_light = ambient
        world.visual = visual

    def visual_geometries(self, visual, name):
        for index, shape in enumerate(visual.render_shapes):
            yield from self.visual_shapes(shape, f"{name}_visual_{index}")

    def fixed_visual_bodies(self):
        from motrixsim import msd

        for name, visual in render_only_components(self.scene):
            pose = visual.entity.pose
            link = msd.Link()
            link.name, link.local_translation, link.local_rotation = name, pose.p, xyzw(pose.q)
            link.geoms = list(self.visual_geometries(visual, name))
            body = msd.Body()
            body.link = link
            yield body

    def actor_link(self, entity, rigid, name):
        from motrixsim import msd
        from sapien import render

        link = msd.Link()
        link.name = name
        geoms = [geom for i, shape in enumerate(rigid.collision_shapes)
                 for geom in self.collision_shapes(shape, f"{name}_collision_{i}", name)]
        if geoms:
            self.collision_links.setdefault(entity.name, set()).add(name)
            self.collision_owners.update((g.name, str(entity.per_scene_id)) for g in geoms)
        visual = entity.find_component_by_type(render.RenderBodyComponent)
        if visual is not None:
            geoms.extend(self.visual_geometries(visual, name))
        link.geoms = geoms
        return link

    def articulation(self, art, name, actuators):
        from motrixsim import msd

        native_links = art.get_links()
        root = native_links[0]
        links = {}
        for link in native_links:
            key = name if link.is_root else f"{name}_{link.name}"
            converted = self.actor_link(link.entity, link, key)
            converted.inertial = inertia(link)
            links[link.name] = converted

        bindings = {}
        tree = {}
        for native in art.get_joints():
            if native.parent_link is None:
                continue
            target = links[native.child_link.name]
            child = native.pose_in_child
            local = native.pose_in_parent * child.inv()
            target.local_translation = local.p
            target.local_rotation = xyzw(local.q)
            tree.setdefault(native.parent_link.name, []).append(native.child_link.name)
            if native.type == "fixed":
                continue
            mapping = {"revolute": msd.JointType.Revolute, "revolute_unwrapped": msd.JointType.Revolute,
                       "prismatic": msd.JointType.Slide}
            if native.type not in mapping:
                raise ValueError(f"Unsupported articulation joint {native.name}: {native.type}")
            joint = msd.Joint()
            joint.type_ = mapping[native.type]
            joint.name = f"{name}_{native.name}"
            joint.axis = child.to_transformation_matrix()[:3, 0].copy()
            joint.pos = child.p
            joint.armature = np.asarray(native.armature).item()
            joint.friction_loss = native.friction
            lo, hi = native.limits[0]
            if np.isfinite([lo, hi]).all():
                joint.pos_limit = msd.Range(float(lo), float(hi))
            target.joints = [joint]
            bindings[native.name] = joint.name
            if native.stiffness > 0 or native.damping > 0:
                drive = msd.PositionParam()
                drive.kp = native.stiffness
                drive.damping_type, drive.damping_value = msd.DampingType.Kv, native.damping
                drive.implicit_stiffness = True
                actuator = msd.Actuator()
                actuator.name = joint.name + "_drive"
                actuator.actuator_type = msd.ActuatorType.position(drive)
                actuator.target = msd.ActuatorTarget.joint(joint.name)
                if np.isfinite(native.force_limit) and native.force_limit > 0:
                    actuator.forcerange = msd.Range(-native.force_limit, native.force_limit)
                actuators.append(actuator)
                self.articulation_drives[actuator.name] = native

        def assemble(key):
            link = links[key]
            link.children = [assemble(child) for child in tree.get(key, ())]
            return link

        self.articulation_joints[name] = [bindings[joint.name] for joint in art.get_active_joints()]
        root_link = assemble(root.name)
        root_link.local_translation = art.get_root_pose().p
        root_link.local_rotation = xyzw(art.get_root_pose().q)
        body = msd.Body()
        body.link = root_link
        if root.joint.type != "fixed":
            free = msd.FreeJoint()
            free.name = name
            body.free = free
            self.dynamic[name] = (root.entity, root)
        return body

    def configure_robot_actuators(self, actuators):
        from motrixsim import msd

        for actuator in actuators:
            native = self.native_drives[actuator.target.value]
            if native.drive_mode != "force" or native.stiffness <= 0 or native.force_limit <= 0:
                raise ValueError(f"Unsupported SAPIEN drive on {native.name}")
            drive = msd.PositionParam()
            drive.kp, drive.damping_value = native.stiffness, native.damping
            drive.damping_type, drive.implicit_stiffness = msd.DampingType.Kv, True
            actuator.actuator_type = msd.ActuatorType.position(drive)
            actuator.forcerange = msd.Range(-native.force_limit, native.force_limit)

    def configure_robot_links(self, link):
        native = self.robot_links[link.name]
        link.inertial = inertia(native)
        finger = native.joint is not None and native.joint.name in self.finger_joints
        if finger:
            self.finger_links.add(link.name)
        geoms = link.geoms
        enabled = [(i, geom) for i, geom in enumerate(geoms) if
                   geom.collision_mask.collide_group or geom.collision_mask.collide_with]
        if len(enabled) != len(native.collision_shapes):
            raise ValueError(f"Different collision shape inventory on ALOHA link {link.name}: "
                             f"SAPIEN {len(native.collision_shapes)}, MotrixSim {len(enabled)}")
        by_index = {}
        for (index, geom), shape in zip(enabled, native.collision_shapes, strict=True):
            name = geom.name or f"{link.name}_{'finger_geom' if finger else 'collision'}_{index}"
            pieces = self.collision_shapes(shape, name, link.name, finger=finger)
            by_index[index] = pieces
            if finger:
                self.finger_geometry_names.update(piece.name for piece in pieces)
        link.geoms = [piece for index, geom in enumerate(geoms) for piece in by_index.get(index, (geom,))]
        joints = link.joints
        for joint in joints:
            source = self.native_drives[joint.name]
            # SAPIEN's live drive limit replaces the effort limit on the URDF
            # joint, and is applied exactly once by the position actuator.
            joint.actuator_force_limit = None
            joint.armature = float(np.asarray(source.armature).item())
        link.joints = joints
        for name, config in self.cameras.items():
            if config["mount"] == link.name:
                link.cameras = [self.camera(config, name)]
        children = link.children
        for child in children:
            self.configure_robot_links(child)
        link.children = children

    def compiled_robot_drives(self):
        drives = {}
        actuators = self.model.low.actuators
        for name, source in self.native_drives.items():
            joint, actuator = self.joints[name], self.actuators[name]
            expected = [source.stiffness, source.damping, float(np.asarray(source.armature).item())]
            compiled = actuators[actuator.index]
            if (not np.allclose([compiled.stiffness, compiled.damping, joint.armature], expected, atol=1e-6, rtol=1e-6)
                    or not np.allclose(compiled.force_range, [-source.force_limit, source.force_limit])
                    or not np.allclose(joint.range, np.asarray(source.limits).reshape(2), atol=1e-6, rtol=1e-6)):
                raise ValueError(f"Different compiled drive on ALOHA joint {name}")
            drives[name] = {"stiffness": compiled.stiffness, "damping": compiled.damping,
                            "armature": joint.armature, "force_limit": source.force_limit}
        return drives

    @staticmethod
    def camera(config, name):
        from motrixsim import msd

        pose = config["pose_wxyz"]
        width, height = config["size"]
        camera = msd.Camera(
            name=name, position=pose[:3], orientation=xyzw(pose[3:]), fovy=config["fovy"],
            znear=config["near"], zfar=config["far"], resolution_x=width, resolution_y=height,
        )
        if config["mount"] is not None:
            camera.position_track = msd.PositionTrack.FixedLocal
            camera.rotation_track = msd.RotationTrack.FixedLocal
        return camera

    def geometry(self, name, pose):
        from motrixsim import msd

        geom = msd.Geometry()
        geom.name = name
        geom.position, geom.orientation = pose.p, xyzw(pose.q)
        return geom

    def mesh(self, geom, vertices, triangles, normal=None, uv=None):
        from motrixsim import msd

        from mxf.benchmarks.robotwin.surfaces import mesh_asset

        self.meshes[geom.name] = mesh_asset(geom.name, vertices, triangles, normal, uv)
        geom.shape, geom.mesh = msd.ShapeType.Mesh, geom.name

    def collision_shapes(self, shape, name, owner, *, finger=False):
        from motrixsim import msd
        from sapien import Pose

        kind = type(shape).__name__.removeprefix("PhysxCollisionShape")
        local = shape.local_pose
        if kind in {"Plane", "Capsule", "Cylinder"}:
            root = 2**-0.5
            local = local * Pose(q=[root, 0, root, 0])
        geom = self.geometry(name, local)
        group, mask, exclusions, _ = shape.get_collision_groups()
        if exclusions:
            raise ValueError(f"Unmapped PhysX exclusion bits on {name}: {exclusions}")
        coll = geom.collision_mask
        coll.collide_group, coll.collide_with = int(group), int(mask)
        geom.collision_mask = coll
        vis = geom.visual
        vis.group = 0
        geom.visual = vis
        pieces = [geom]
        if kind == "Plane":
            geom.shape = msd.ShapeType.InfinitePlane
        elif kind == "Box":
            geom.shape, geom.size = msd.ShapeType.Box, shape.half_size.tolist()
        elif kind in {"Cylinder", "Capsule", "Sphere"}:
            geom.shape = getattr(msd.ShapeType, kind)
            geom.size = [shape.radius, getattr(shape, "half_length", 0), 0]
        elif kind in {"ConvexMesh", "TriangleMesh"}:
            vertices = np.asarray(shape.vertices) * shape.scale
            from mxf.benchmarks.robotwin.surfaces import hull_key, small_convex_cover
            key = hull_key(vertices, shape.triangles) if kind == "ConvexMesh" and self.rejected_convexes else None
            if key in self.rejected_convexes:
                pieces, self.collision_covers[name] = small_convex_cover(geom, key, vertices, shape.triangles)
            else:
                self.mesh(geom, vertices, shape.triangles)
        else:
            raise ValueError(f"Unsupported SAPIEN collision shape {kind} for {name}")
        geometry = hashlib.sha256(kind.encode())
        geometry.update(np.asarray([*geom.position, *geom.orientation, *geom.size], dtype="<f4").tobytes())
        if kind in {"ConvexMesh", "TriangleMesh"}:
            geometry.update(vertices.astype("<f4").tobytes())
            geometry.update(np.asarray(shape.triangles, "<u4").tobytes())
        self.native_collision_signatures[name] = geometry.hexdigest()
        for piece in pieces:
            piece.collision_mask, piece.visual = geom.collision_mask, geom.visual
            self.surface_materials.bind(piece, shape, owner, finger=finger)
        return pieces

    def color_texture_path(self, bitmap):
        if bitmap.filename:
            return Path(bitmap.filename).resolve(strict=True)
        # SAPIEN exposes GLB images as live textures with an empty filename.
        # Keep one lossless file per image for the MotrixSim renderer.
        for original, path in self.embedded_textures:
            if original == bitmap:
                return path
        from PIL import Image

        pixels = np.ascontiguousarray(bitmap.download())
        if pixels.dtype != np.uint8 or pixels.shape[:2] != (bitmap.height, bitmap.width):
            raise ValueError(f"Unsupported embedded RoboTwin color texture {pixels.shape} {pixels.dtype}")
        digest = hashlib.sha256(str(pixels.shape).encode())
        digest.update(memoryview(pixels).cast("B"))
        path = self.output.resolve() / f"embedded-{digest.hexdigest()}.png"
        if not path.exists():
            image = pixels[:, :, 0] if pixels.ndim == 3 and pixels.shape[2] == 1 else pixels
            with tempfile.TemporaryDirectory(dir=self.output) as tmp:
                staged = Path(tmp) / path.name
                Image.fromarray(image).save(staged, compress_level=1)
                staged.replace(path)
        self.embedded_textures.append((bitmap, path))
        return path

    def visual_shapes(self, shape, basename):
        from motrixsim import msd
        from sapien import render

        # SAPIEN returns unit mesh parts for these three primitive classes.
        if isinstance(shape, render.RenderShapeBox):
            scale = shape.half_size
        elif isinstance(shape, render.RenderShapeSphere):
            scale = np.full(3, shape.radius)
        elif isinstance(shape, render.RenderShapeCylinder):
            scale = np.array([shape.half_length, shape.radius, shape.radius])
        else:
            scale = np.asarray(getattr(shape, "scale", np.ones(3)))
        for i, part in enumerate(shape.parts):
            geom = self.geometry(f"{basename}_{i}", shape.local_pose)
            uv = part.get_vertex_uv()
            normals = part.get_vertex_normal() / scale
            lengths = np.linalg.norm(normals, axis=1, keepdims=True)
            np.divide(normals, lengths, out=normals, where=lengths > 0)
            self.mesh(geom, np.asarray(part.vertices) * scale, part.triangles, normals, uv)
            mat = msd.Material()
            mat.name = geom.name
            source = part.material
            mat.color = list(source.base_color)
            mat.roughness = source.roughness
            mat.metallic = source.metallic
            bitmap = source.base_color_texture
            if bitmap is not None:
                path = self.color_texture_path(bitmap)
                if len(uv) == len(part.vertices):
                    key = (path, bitmap.is_srgb)
                    name = self.texture_sources.get(key)
                    if name is None:
                        name = f"texture_{len(self.texture_sources)}"
                        texture = msd.Texture()
                        texture.name, texture.type_ = name, msd.TextureType.D2
                        texture.source = msd.TextureSource.file(path)
                        texture.color_space = msd.ColorSpace.Srgb if bitmap.is_srgb else msd.ColorSpace.Linear
                        self.textures[name] = texture
                        self.texture_sources[key] = name
                    mat.texture_name = name
                    mat.tex_origin = msd.TexcoordOrigin.TopLeft
                else:
                    self.texture_without_uv.add(path)
            vis = geom.visual
            vis.group, vis.material = 1, mat.name
            geom.visual = vis
            mask = geom.collision_mask
            mask.collide_group, mask.collide_with = 0, 0
            geom.collision_mask = mask
            self.materials[mat.name] = mat
            yield geom

    def step(self, positions, velocities):
        bias = {
            name: value
            for chain, names in self.arm_bias
            for name, value in zip(names, chain.get_bias_force(self.bias_data), strict=True)
        }
        for name, pos, speed in zip(self.active_names, positions, velocities, strict=True):
            drive = self.native_drives[name]
            correction = (drive.damping * speed + bias.get(name, 0)) / drive.stiffness
            self.actuators[name].set_ctrl(self.data, float(pos + correction))
        for name, drive in self.articulation_drives.items():
            if drive.stiffness <= 0 and drive.drive_velocity_target.item() != 0:
                raise ValueError(f"Unsupported velocity-only task drive {name}")
            target = drive.drive_target.item()
            if drive.stiffness > 0:
                target += drive.damping * drive.drive_velocity_target.item() / drive.stiffness
            self.model.get_actuator(name).set_ctrl(self.data, target)
        self.model.step(self.data)
        self.bias_data = self.data
        if not np.isfinite(self.data.dof_pos).all() or not np.isfinite(self.data.dof_vel).all():
            raise FloatingPointError("The MotrixSim RoboTwin scene diverged")
        self.sync_task_state()

    def actor_velocity(self, rigid):
        base = self.free_bases.get(rigid.entity.per_scene_id)
        if base is None:
            if not hasattr(rigid, "joint") or rigid.joint.type != "fixed":
                raise ValueError(f"Missing MotrixSim floating base for {rigid.entity.name}")
            return np.zeros(6)
        from mxf.geometry import rotation
        frame = rotation(base.get_rotation(self.data))
        omega = frame @ base.get_local_angular_velocity(self.data)
        linear = base.get_global_linear_velocity(self.data) + np.cross(omega, frame @ rigid.cmass_local_pose.p)
        return np.r_[linear, omega]

    def sync_task_state(self):
        from sapien import Pose

        self.robot.set_qpos([joint.get_dof_pos(self.data).item() for joint in self.joints.values()])
        self.robot.set_qvel([joint.get_dof_vel(self.data).item() for joint in self.joints.values()])
        for name, (entity, _) in self.dynamic.items():
            pose = self.model.get_link(name).get_pose(self.data)
            value = Pose(pose[:3], pose[[6, 3, 4, 5]])
            if name in self.articulations:
                self.articulations[name].set_root_pose(value)
            else:
                entity.set_pose(value)
        for name, art in self.articulations.items():
            joints = [self.model.get_joint(joint) for joint in self.articulation_joints[name]]
            art.set_qpos([joint.get_dof_pos(self.data).item() for joint in joints])
            art.set_qvel([joint.get_dof_vel(self.data).item() for joint in joints])

    def contacts(self):
        query = self.model.get_contact_query(self.data)
        names = self.model.geom_names
        return [[name, names[j]] for name, i in self.finger_geoms.items()
                for j in query.contacting_geoms(i) if names[j]]

    def actors_touching(self, first, second):
        query = self.model.get_contact_query(self.data)
        target = self.actor_geoms.get(second, set())
        return any(target.intersection(query.contacting_geoms(index)) for index in self.actor_geoms.get(first, ()))

    def finger_contact_positions(self, actor):
        if actor != self.contact_actor:
            raise ValueError(f"RoboTwin contact points were not configured for {actor}")
        positions = []
        for sensor in self.point_sensors:
            report = self.model.get_sensor_value(sensor, self.data)
            count = int(report[0])
            points = report[1:].reshape(-1, 3)
            if count > len(points):
                raise ValueError(f"MotrixSim contact sensor {sensor} exceeded its point capacity")
            positions.extend(points[:count])
        return positions

    def start_renderer(self):
        return self.rgb.start()

    def frames(self):
        return self.rgb.frames()

    def relight_frames(self):
        from mxf.benchmarks.robotwin.rendering import RelitScene

        if self.relit is None:
            self.relit = RelitScene(self)
        return self.relit.capture(self)

    def close(self):
        try:
            self.rgb.close()
        finally:
            if self.relit is not None:
                self.relit.close()
                self.relit = None
