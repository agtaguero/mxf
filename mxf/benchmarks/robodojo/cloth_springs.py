"""Bind the welded PhysX distance springs to the MotrixSim VBD solver."""

from dataclasses import dataclass
import hashlib

import numpy as np


@dataclass
class ClothSprings:
    edges: np.ndarray
    lengths: np.ndarray
    stiffness: np.ndarray
    damping: np.ndarray

    @classmethod
    def read(cls, prim):
        fields = ("springIndices", "springRestLengths", "springStiffnesses", "springDampings")
        return cls(*(np.asarray(prim.GetAttribute("physxParticle:" + key).Get(), dtype=dtype)
                     for key, dtype in zip(fields, ("<i4", "<f4", "<f4", "<f4"), strict=True)))

    def fingerprint(self, particles):
        e, l, k, c = self.edges, self.lengths, self.stiffness, self.damping
        if (l.ndim != 1 or not l.size or e.shape != (l.size, 2) or k.shape != l.shape or c.shape != l.shape
                or np.any(e < 0) or np.any(e >= particles) or np.any(e[:, 0] == e[:, 1])
                or not np.isfinite([l, k, c]).all() or np.any(l <= 0) or np.any(k < 0) or np.any(c < 0)):
            raise ValueError("Invalid released PhysX cloth spring network")
        return hashlib.sha256(b"".join(a.tobytes() for a in (e, l, k, c))).hexdigest()

    def substeps(self, points, mass, dt):
        # A compressed axial spring has negative transverse curvature k*(L/r-1).
        # Keep each vertex's inertial diagonal m/h² above the sum on its incident edges.
        length = np.linalg.norm(points[self.edges[:, 0]].astype(float) - points[self.edges[:, 1]], axis=1)
        if np.any(length <= 0) or not np.isfinite(mass) or mass <= 0:
            raise ValueError("Cannot integrate a collapsed cloth spring or a nonpositive cloth mass")
        curvature = self.stiffness * np.maximum(self.lengths / length - 1., 0.)
        incident = np.bincount(self.edges.ravel(), weights=np.repeat(curvature, 2))
        return max(1, int(np.ceil(dt * np.sqrt(incident.max() / (mass / len(points))))))

    def assign_materials(self, materials, cloth, count):
        values = np.unique(self.stiffness)
        if len(values) > count:
            raise ValueError("More spring materials than available VBD triangle material slots")
        # VBD uses owner triangles for coefficient lookup. Reserve one slot per
        # spring material. Source shear and bend are already axial springs.
        for i, stiffness in enumerate(values):
            length = 1 if i + 1 < len(values) else count - i
            materials.assign_stretch_area(cloth, i, length, materials.add_stretch_area(float(stiffness), 0.))
        materials.assign_bending(cloth, 0, count, materials.add_bending(0.))


def bind_springs(low, core, collision_config, graphs):
    from motrixsim.gpu import build
    from motrixsim.gpu.cloth.constitutive import ClothConstitutiveBuildRef, StretchAreaTermSelection, cloth_constitutive_models
    from motrixsim.gpu.particle.types import ParticleRange
    from motrixsim.gpu.term.model import StretchTermBuilder
    from motrixsim.gpu.term.types import AreaTermId, AreaTermRange
    from motrixsim.gpu.vbd.compiler import VbdCompiler
    from motrixsim.gpu.vbd.model import VbdBindingBuilder, VbdSolverConfigId, VbdSolverConfigTable

    old = low.vbd
    terms, bindings, iterations = StretchTermBuilder(), VbdBindingBuilder(), []
    global_ids = old.global_particle_ids.numpy()
    expected_edges = []
    for index, (binding, graph) in enumerate(zip(old.bindings, graphs, strict=True)):
        start = int(global_ids[binding.particles.start])
        particles = ParticleRange(start, binding.particles.count)
        edges = np.sort(graph.edges, axis=1) + start
        stretch = terms.add(edges, graph.lengths, low.particle.particle_count)
        original_area = binding.compiled.area_terms
        area = AreaTermRange(AreaTermId(original_area.start), original_area.count)
        _, slots = np.unique(graph.stiffness, return_inverse=True)
        selection = StretchAreaTermSelection(stretch, area, slots.astype(np.int32))
        constitutive = ClothConstitutiveBuildRef(cloth_constitutive_models.get("stretch_area"), selection)
        bindings.add(particles, VbdSolverConfigId(index), constitutive=constitutive, triangles=binding.triangles,
                     bending_owner_triangles=np.empty(0, np.int32))
        expected_edges.append(edges)
        iterations.append(binding.iteration_count)
    low.stretch_term = terms.finalize()
    compiler = VbdCompiler(low.particle, stretch_term=low.stretch_term, area_term=low.area_term,
                           membrane_term=low.membrane_term, bending_term=low.bending_term, pin_term=low.pin_term)
    low.vbd = compiler.compile(bindings.finalize(), VbdSolverConfigTable(tuple(iterations)), old.stiffness_damping,
                               low.cloth_parameters, low.cloth_parameter_assignments)
    compiled = low.vbd.stretch
    np.testing.assert_array_equal(low.vbd.global_particle_ids.numpy()[compiled.particle_ids.numpy()], np.concatenate(expected_edges))
    np.testing.assert_array_equal(compiled.rest_length.numpy(), np.concatenate([g.lengths for g in graphs]))
    np.testing.assert_array_equal(compiled.coefficients.numpy()[compiled.coefficient_slot.numpy()],
                                  np.concatenate([g.stiffness for g in graphs]))

    # Collision response, worksets and coloring carry the solver's generation.
    # Finish rebuilding them before allocating SceneData or capturing a CUDA graph.
    low.collision, low.coupler = build.compile_scene_collision(core, low, collision_config)
    low.response_workset_layout_requirements = build.compile_response_workset_layout_requirements(low.collision)
    low.vbd_contact_response_plan = build.compile_vbd_contact_response_plan(low.vbd, low.collision)
    low.vbd_contact_workset_layout = build.compile_vbd_contact_workset_layout(low.vbd, low.response_workset_layout_requirements)
    if low.mpm is not None:
        low.mpm_contact_response_plan = build.compile_mpm_contact_response_plan(low.mpm, low.collision)


class ClothStep:
    """Advance the VBD scene with the source speed limit and free-flight momentum."""

    def __init__(self, model, data, particle, solver, samples, dt):
        self.model, self.data, self.particle, self.solver, self.dt = model, data, particle, solver, dt
        self.ids = model.low.vbd.global_particle_ids.numpy()
        self.groups = []
        self.peak_speed = 0.
        velocities = particle.velocity.numpy()[0]
        for binding, row in zip(model.low.vbd.bindings, samples, strict=True):
            group = binding.particles
            ids = self.ids[group.start:group.start + group.count]
            self.groups.append((ids, row.get("max_velocity_m_s"), row["gravity"], velocities[ids].mean(0, dtype=float)))

    def step(self):
        before = self.particle.position.numpy()[0]
        self.model.step(self.data)
        workset = self.solver.contact_workset
        if self.solver.invalid_state.numpy().any() or self.solver.failed_block_count.numpy().any() or workset.status.numpy().any():
            raise ValueError("Invalid MotrixSim cloth solve or contact workset")
        positions = self.particle.position.numpy()[0]
        velocities = self.particle.velocity.numpy()[0]
        free_flight = not workset.counts.numpy().any()
        for ids, limit, gravity, mean in self.groups:
            v = velocities[ids]
            if not np.isfinite(v).all() or not np.isfinite(positions[ids]).all():
                raise ValueError("Nonfinite MotrixSim cloth phase space")
            if free_flight:
                # Internal spring forces cancel for a free cloth. Recover the
                # translational mode lost to f32 roundoff in short VBD steps.
                v += mean + self.dt * gravity - v.mean(0, dtype=float)
            speeds = np.linalg.norm(v, axis=1)
            limited = speeds > limit if limit is not None else np.zeros(len(ids), dtype=bool)
            if limited.any():
                v[limited] *= (limit / speeds[limited])[:, None]
            update = np.ones(len(ids), dtype=bool) if free_flight else limited
            positions[ids[update]] = before[ids[update]] + self.dt * v[update]
            velocities[ids] = v
            mean[:] = v.mean(0, dtype=float)
            self.peak_speed = max(self.peak_speed, float(np.linalg.norm(v, axis=1).max()))
        self.particle.velocity.assign(velocities[None])
        self.particle.position.assign(positions[None])
        self.solver.working_position.assign(np.ascontiguousarray(positions[self.ids][None]))
