"""Four-axis external-force fixture over the accepted floating-origin FEM.

Material/contact/mesh are inherited unchanged. B1 admission still requires
measured momentum balance; D1 uses the exact contact displacement interval.
"""
import argparse, importlib, json, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from benchmark_v4.physics.rigid_samples import pack
from benchmark_v4.data.provenance import source_inventory

class FlexGPU:

    def __init__(self, s, project, execution='graph', rotation_math='baseline', *, universa=True, floating_frame=False):
        frozen = Path(project) / 'runtime'
        sys.path.insert(0, str(frozen))
        import warp as wp, newton
        from isaac_tacforge.config import scenario_plan, digest
        from benchmark_v4.physics.isaac import geometry
        from benchmark_v4.data.pilot import half_height
        from benchmark_v4.physics.isaac_flex_fixture import build
        if not universa:
            raise ValueError('This FEM fixture requires Universa80')
        self.wp = wp
        from benchmark_v4.physics.universa import attach_fem, flat_case, plan as universa_plan
        plan = universa_plan('flex', flat_case())
        cfg = plan['sensor']
        plan['protocol'].update(shape=s.shape, geometry_parts=geometry(s), half_height_m=half_height(s),
                                offset_uv_m=list(s.uv_m), capture_solver_step=False)
        kwargs = {'sensor_attachment': attach_fem}
        self.plan = plan
        self.frozen = frozen
        self.m, self.pipe, self.solver, self.s0, self.s1, self.ctl, self.info = build(plan, 'cuda:0', **kwargs)
        self.contacts = self.pipe.contacts()
        self.ac = self.solver.area_contact
        self.obj = self.info['indenter_body']
        if rotation_math == 'stable':
            from benchmark_v4.physics.fem_stable_contact import install
            install(self.ac)
        elif rotation_math != 'baseline':
            raise ValueError(rotation_math)
        self.origin = importlib.import_module('floating_origin').FloatingOrigin(self.m, self.solver, self.s0, self.s1, self.obj)
        self.floating_frame = floating_frame
        if floating_frame:
            from benchmark_v4.physics.floating_frame import FloatingFrame
            self.origin = FloatingFrame(self.m,self.solver,self.s0,self.s1,self.obj)
        self.dt = cfg['solver']['dt_s']
        assert self.dt == s.dt_s
        self.vid = np.arange(self.info['guide_v_index'], self.info['guide_v_index'] + 4)
        self.initial = np.asarray(self.info['initial_center'])
        self.ids = self.ac.ids.numpy()
        self.weights = self.ac.w.numpy()
        self.rest = self.info['rest']
        self.tet = self.info['tet']
        self.det0 = self.det(self.rest)
        self.mass = float(self.m.body_mass.numpy()[self.obj])
        self.I = self.m.body_inertia.numpy()[self.obj]
        np.testing.assert_allclose(self.m.body_com.numpy()[self.obj], 0.0, atol=1e-10)
        self.runtime = dict(physics='Newton GripperVBD two-way area-contact extension; Isaac environment', newton=newton.__version__, warp=wp.__version__, dt_s=self.dt)
        self.report_application_moment = universa
        if rotation_math != 'baseline':
            self.runtime['rotation_math'] = rotation_math
        if floating_frame:
            self.runtime['numerical_frame'] = 'candidate common translation+rotation; whole world and velocities'
        self.time = 0.0

    def det(self, x):
        p = x[self.tet]
        return np.linalg.det(np.stack([p[:, j] - p[:, 0] for j in (1, 2, 3)], -1))

    def state(self):
        pose = self.s0.body_q.numpy()[self.obj]
        vel = self.s0.body_qd.numpy()[self.obj]
        return (np.r_[pose[:3] - self.initial, Rotation.from_quat(pose[3:]).as_euler('xyz')[2]], np.r_[vel[:3], vel[5]].astype(float))

    def step(self, f, sample):
        wp = self.wp
        self.s0.clear_forces()
        jf = np.zeros(self.m.joint_dof_count, np.float32)
        jf[self.vid] = f
        self.ctl.joint_f.assign(jf)
        if sample:
            previous_velocity = self.s0.body_qd.numpy()[self.obj].copy()
        self.origin.begin()
        self.pipe.collide(self.s0, self.contacts)
        self.ac.collide(self.s0)
        self.solver.step(self.s0, self.s1, self.ctl, self.contacts, self.dt)
        for key in ('body_q', 'body_qd', 'particle_q', 'particle_qd'):
            wp.copy(getattr(self.s0, key), getattr(self.s1, key))
        if sample:
            x = self.s0.particle_q.numpy()
            bq = self.s0.body_q.numpy()
            cp = self.ac.cp.numpy()
            R = Rotation.from_quat(bq[self.obj, 3:])
            point = np.einsum('ij,ijk->ik', self.weights, x[self.ids])
            velocity = self.s0.body_qd.numpy()[self.obj]
            vo = velocity[:3] + np.cross(velocity[3:], point - bq[self.obj, :3])
            vs = np.einsum('ij,ijk->ik', self.weights, self.s0.particle_qd.numpy()[self.ids])
            normals = R.apply(self.ac.normal.numpy())
            fn = self.ac.sample_normal.numpy()
            force = -self.ac.samples.numpy()
            gaps = np.einsum('ij,ij->i', np.einsum('ij,ijk->ik', self.weights, x[self.ids]) - (R.apply(cp) + bq[self.obj, :3]), normals) - 3.5e-05
        self.origin.end()
        self.time += self.dt
        if not sample:
            return None
        if self.floating_frame:
            rotation = self.origin.rotation()
            force, normals, vo, vs = [v @ rotation.T for v in (force,normals,vo,vs)]
            R = Rotation.from_matrix(rotation)*R
        bq = self.s0.body_q.numpy()
        vel = self.s0.body_qd.numpy()[self.obj]
        x = self.s0.particle_q.numpy()
        pos = np.einsum('ij,ijk->ik', self.weights, x[self.ids])
        J = self.det(x) / self.det0
        if not np.isfinite(J).all() or J.min() <= 0:
            raise RuntimeError('inverted/nonfinite FEM')
        packed = []
        active = np.flatnonzero(fn > 0.0)
        for i in active:
            n = normals[i]
            axis = np.eye(3)[np.argmin(abs(n))]
            t = np.cross(n, axis)
            t /= np.linalg.norm(t)
            frame = np.array([n, t, np.cross(n, t)])
            packed.append(pack(i, pos[i], force[i], gaps[i], fn[i], frame, [-1, -1], vo[i], vs[i]))
        accel = (vel - previous_velocity) / self.dt
        M = np.diag([self.mass] * 3 + [self.I[2, 2]])
        reaction = np.r_[-force.sum(0), np.cross(pos - bq[self.obj, :3], -force).sum(0)[2]]
        z = np.zeros(4)
        snapshot = dict(M=M, qacc=np.r_[accel[:3], accel[5]], qfrc_bias=z, qfrc_actuator=z,
                        qfrc_applied=np.asarray(f), qfrc_passive=z, qfrc_constraint=reaction,
                        actual_position_m=bq[self.obj, :3], native_time_s=self.time - self.dt,
                        body_q=bq, body_qd=self.s0.body_qd.numpy(), points_m=x, tet_J=J,
                        particle_velocity_mps=self.s0.particle_qd.numpy(),
                        solver_niter=self.plan['sensor']['solver']['iterations'], sample_state_time_s=self.time)
        if self.report_application_moment:
            # VBD applies the rigid reaction at its tool-side projected point.
            # Material sample coordinates are retained separately for readout.
            snapshot['native_tool_witness_moment_on_sensor_Nm'] = np.cross(
                R.apply(cp[active]),force[active]).sum(0)
        return snapshot, packed

    def reference_extra(self):
        return dict(points_m=self.rest, top=self.info['top'].reshape(-1), bottom=self.info['bottom'], surface_triangles=self.info['pad_tri'], tetrahedra=self.tet, sample_ids=self.ids, sample_weights=self.weights, sample_area_m2=self.ac.area.numpy())

    def config(self):
        return dict(sensor=self.plan['sensor'], runtime=self.runtime, inherited_source=source_inventory(self.frozen), resolved_plan=self.plan, initial_center=self.initial.tolist(), state_snapshot='qpos/qvel/commands are interval-start time_s; body_q/body_qd/points_m/contact are interval-end sample_state_time_s=time_s+dt', force_reference_semantics='independent linear momentum increment minus external load; target COM at body origin; zero gravity; no linear guide constraints active', qfrc_constraint_semantics='sum of native area-contact extension reactions; not a MuJoCo generalized-force buffer', point_velocity_semantics='interval-end native body spatial velocity evaluated at world quadrature point; native particle velocities barycentrically interpolated at the same point; never read finalized body_q_prev')

    def save(self, w):
        w.json('scene.json', dict(body_labels=self.m.body_label, indenter_body=self.obj, shapes=[p | dict(body=self.obj, role='indenter') for p in self.info['shape_parts']]))

    def constraints_clear(self, q):
        return bool(np.all(abs(q[:3]) < 0.9) and abs(q[3]) < 99 and np.all(self.m.joint_target_ke.numpy() == 0) and np.all(self.m.joint_target_kd.numpy() == 0))

    def finish(self):
        self.wp.synchronize()
        return self.time
