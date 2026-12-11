"""B1/D1 extension preserving each accepted method's native mechanics.

The fixture has four controlled DOFs; spring DOFs and their actuators remain
native. Force balance uses full-system mass rows, not indenter mass alone.
"""
import argparse, json
from dataclasses import replace
from pathlib import Path
import numpy as np
from benchmark_v4.physics.rigid_samples import GPU, pack

class MethodGPU(GPU):

    def __init__(self, s, project, method, solver_tolerance=None, jacobian=None, parallel_jacobian=False, vectorized=False,
                 *, sensor_config=None):
        self.parallel_adapter = None
        self.vectorized = vectorized
        if parallel_jacobian:
            raise NotImplementedError('V4 has no admitted accelerated Hydro readback/Jacobian path')
        self.method = method
        self.compatibility = None
        self.case = s
        import warp as wp, newton
        from benchmark_v4.physics.isaac_fixture import build
        self.wp = wp
        options = {} if sensor_config is None else {'sensor_config': sensor_config}
        self.m, self.solver, self.pipe, self.contacts, self.s0, self.s1, self.ctl, self.info = build(
            s, project, method, solver_tolerance, jacobian, **options)
        from isaac_tacforge.backends.rigid import solved_contacts
        from isaac_tacforge.backends.gpu_step import install_exact_step
        self.read = solved_contacts
        self.dt = s.dt_s
        self.obj = self.info['body']
        self.qids = np.arange(self.info['qstart'], self.info['qstart'] + 4)
        self.vid = np.arange(self.info['vstart'], self.info['vstart'] + 4)
        assert self.solver.mj_model.nv == len(self.info['ball_bodies']) + 4
        import mujoco
        names = [mujoco.mj_id2name(self.solver.mj_model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(self.solver.mj_model.njnt)]
        assert all(('indenter' in names[int(self.solver.mj_model.dof_jntid[v])] for v in self.vid)), names
        self.graph = install_exact_step(self.solver) if s.execution == 'graph' else None
        import importlib.metadata
        self.runtime = dict(physics='Newton SolverMuJoCo + MJWarp; Isaac environment, no PhysX step', newton=newton.__version__, warp=wp.__version__, mujoco=mujoco.__version__, isaacsim=importlib.metadata.version('isaacsim'), dt_s=self.dt)
        self.runtime['host_solver_tolerance']=float(self.solver.mj_model.opt.tolerance)
        self.runtime['effective_gpu_solver_tolerance']=self.solver.mjw_model.opt.tolerance.numpy().tolist()
        self.surface_tri = []
        self.surface_depth = []
        self.surface_offsets = [0]

    def state(self):
        return (self.s0.joint_q.numpy()[self.qids].astype(float), self.s0.joint_qd.numpy()[self.vid].astype(float))

    def step(self, f, sample):
        force = np.zeros(self.m.joint_dof_count, dtype=np.float32)
        force[self.vid] = f
        self.ctl.joint_f.assign(force)
        self.s0.clear_forces()
        if sample:
            bodyq = self.s0.body_q.numpy().copy()
            allv = self.s0.joint_qd.numpy().astype(float)
            allq = self.s0.joint_q.numpy().astype(float)
            qvel = allv[self.vid]
        if self.method == 'hydroelastic':
            self.pipe.collide(self.s0, self.contacts)
            hs = self.pipe.hydroelastic_sdf
            if any((int(a.numpy()[0]) > b.shape[0] for a, b in zip(hs.iso_buffer_counts, hs.iso_buffer_coords))):
                raise RuntimeError('hydro buffer overflow')
            if int(self.contacts.rigid_contact_count.numpy()[0]) > self.contacts.rigid_contact_max:
                raise RuntimeError('contact overflow')
            if sample:
                sf = hs.get_contact_surface()
                n = int(sf.face_contact_count.numpy()[0])
                if n > sf.max_num_face_contacts:
                    raise RuntimeError('hydro face overflow')
                self.surface_tri.append(sf.contact_surface_point.numpy()[:3 * n].reshape(-1, 3, 3).copy())
                self.surface_depth.append(sf.contact_surface_depth.numpy()[:n].copy())
                self.surface_offsets.append(self.surface_offsets[-1] + n)
        self.solver.step(self.s0, self.s1, self.ctl, self.contacts, self.dt)
        if sample:
            d = self.solver.mjw_data
            terms = {n: getattr(d, n).numpy()[0].astype(float) for n in ('qacc', 'qfrc_bias', 'qfrc_actuator', 'qfrc_applied', 'qfrc_passive', 'qfrc_constraint')}
            terms = {n: v if n == 'qacc' else v[self.vid] for n, v in terms.items()}
            packed = []
            center = bodyq[self.obj, :3]
            if self.vectorized:
                raise NotImplementedError('V4 has no admitted accelerated Hydro readback/Jacobian path')
            else:
                for element, pos, R, fcontact, torque, gap, fn, g0, g1, mu in self.read(self.solver, np.zeros(3), np.eye(3)):
                    vo = qvel[:3] + np.cross([0.0, 0.0, qvel[3]], pos - center)
                    vs = np.array([0.0, 0.0, allv[element]]) if self.method == 'spring_balls' else np.zeros(3)
                    packed.append(pack(element, pos, fcontact, gap, fn, R, [g0, g1], vo, vs))
            mass = d.qM.numpy()[0].astype(float)
            if mass.shape != (self.solver.mj_model.nv, self.solver.mj_model.nv):
                import mujoco
                dense = np.empty((self.solver.mj_model.nv, self.solver.mj_model.nv))
                mujoco.mj_fullM(self.solver.mj_model, dense, mass.reshape(-1))
                mass = dense
            snapshot = dict(M=mass[self.vid], **terms, actual_position_m=center, full_qpos=allq, full_qvel=allv, body_q=bodyq, native_time_s=float(d.time.numpy()[0]) - self.dt, solver_niter=int(d.solver_niter.numpy()[0]))
        self.s0, self.s1 = (self.s1, self.s0)
        return (snapshot, packed) if sample else None

    def constraints_clear(self, q):
        m = self.solver.mj_model
        jids = np.unique(m.dof_jntid[self.vid])
        limited = m.jnt_limited[jids].astype(bool)
        return m.neq == 0 and (not m.dof_frictionloss[self.vid].any()) and np.all(q[limited] > m.jnt_range[jids][limited, 0] + 0.01) and np.all(q[limited] < m.jnt_range[jids][limited, 1] - 0.01)

    def save_extra(self, w):
        if self.method == 'hydroelastic':
            w.npz('native/hydro_surface.npz', triangles_m=np.concatenate(self.surface_tri), depth_m=np.concatenate(self.surface_depth), offsets=np.asarray(self.surface_offsets))

    def config(self):
        return super().config() | dict(parallel_contact_jacobian=self.parallel_adapter, vectorized_native_readback=self.vectorized, force_balance_rows=self.vid.tolist(), point_velocity_source='actual prismatic ball velocity + actual target linear/angular velocity' if self.method == 'spring_balls' else 'fixed hydro pad and actual target linear/angular velocity')
