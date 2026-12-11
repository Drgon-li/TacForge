"""Opt-in VBD numerical frame candidate. No physical force or pose constraint.

Freeze the tool's translation AND orientation for one solve. Transform the whole
world, including world joint anchors and velocities, then undo the transform.
Only zero-gravity, contact-history-disabled fixtures are currently supported.
Material reference gradients stay unchanged: the isotropic energy is objective.
"""
import warp as wp


@wp.kernel
def frame_from_body(q: wp.array[wp.transform], body: int, frame: wp.array[wp.transformd]):
    value=q[body]
    p=wp.transform_get_translation(value)
    r=wp.transform_get_rotation(value)
    frame[0]=wp.transformd(wp.vec3d(p),wp.normalize(wp.quatd(r)))


@wp.func
def pose_in_frame(value: wp.transform, frame: wp.transformd, inverse: int):
    p=wp.vec3d(wp.transform_get_translation(value))
    q=wp.quatd(wp.transform_get_rotation(value))
    c=wp.transform_get_translation(frame)
    r=wp.transform_get_rotation(frame)
    if inverse!=0:
        p=wp.quat_rotate_inv(r,p-c)
        q=wp.quat_inverse(r)*q
    else:
        p=wp.quat_rotate(r,p)+c
        q=r*q
    return wp.transform(wp.vec3(p),wp.quat(wp.normalize(q)))


@wp.kernel
def poses(q: wp.array[wp.transform], frame: wp.array[wp.transformd], inverse: int):
    i=wp.tid()
    q[i]=pose_in_frame(q[i],frame[0],inverse)


@wp.kernel
def world_anchors(q: wp.array[wp.transform], parent: wp.array[int], frame: wp.array[wp.transformd], inverse: int):
    i=wp.tid()
    if parent[i]<0:
        q[i]=pose_in_frame(q[i],frame[0],inverse)


@wp.kernel
def points(x: wp.array[wp.vec3], frame: wp.array[wp.transformd], inverse: int):
    i=wp.tid()
    p=wp.vec3d(x[i])
    c=wp.transform_get_translation(frame[0])
    r=wp.transform_get_rotation(frame[0])
    if inverse!=0:
        p=wp.quat_rotate_inv(r,p-c)
    else:
        p=wp.quat_rotate(r,p)+c
    x[i]=wp.vec3(p)


@wp.kernel
def vectors(v: wp.array[wp.vec3], frame: wp.array[wp.transformd], inverse: int):
    i=wp.tid()
    r=wp.transform_get_rotation(frame[0])
    if inverse!=0:
        r=wp.quat_inverse(r)
    v[i]=wp.vec3(wp.quat_rotate(r,wp.vec3d(v[i])))


@wp.kernel
def spatial_vectors(v: wp.array[wp.spatial_vector], frame: wp.array[wp.transformd], inverse: int):
    i=wp.tid()
    r=wp.transform_get_rotation(frame[0])
    if inverse!=0:
        r=wp.quat_inverse(r)
    a=wp.vec3(v[i][0],v[i][1],v[i][2])
    b=wp.vec3(v[i][3],v[i][4],v[i][5])
    v[i]=wp.spatial_vector(wp.vec3(wp.quat_rotate(r,wp.vec3d(a))),wp.vec3(wp.quat_rotate(r,wp.vec3d(b))))


class FloatingFrame:
    def __init__(self,model,solver,s0,s1,body):
        import numpy as np
        if np.any(model.gravity.numpy()):
            raise ValueError('Floating frame candidate currently requires zero gravity')
        if getattr(solver,'rigid_contact_history',False):
            raise ValueError('Persistent contact-history vectors require explicit frame transport')
        self.m,self.s,self.s0,self.s1,self.body=model,solver,s0,s1,body
        self.frame=wp.zeros(1,dtype=wp.transformd,device=model.device)
        self.pose_arrays=self.unique([model.body_q,s0.body_q,s1.body_q,solver.body_q_prev,solver.body_inertia_q])
        self.point_arrays=self.unique([model.particle_q,s0.particle_q,s1.particle_q,solver.particle_q_prev,solver.inertia])
        self.velocity_arrays=self.unique([s0.particle_qd,s1.particle_qd])
        self.twist_arrays=self.unique([s0.body_qd,s1.body_qd])
        self.reference=[(a,wp.clone(a)) for a in (model.body_q,model.particle_q,model.shape_transform,model.joint_X_p)]

    @staticmethod
    def unique(arrays):
        return list({a.ptr:a for a in arrays if a is not None}.values())

    def transform(self,inverse):
        for array in self.pose_arrays:
            wp.launch(poses,len(array),[array,self.frame,inverse],device=self.m.device)
        for array in self.point_arrays:
            wp.launch(points,len(array),[array,self.frame,inverse],device=self.m.device)
        for array in self.velocity_arrays:
            wp.launch(vectors,len(array),[array,self.frame,inverse],device=self.m.device)
        for array in self.twist_arrays:
            wp.launch(spatial_vectors,len(array),[array,self.frame,inverse],device=self.m.device)
        for array,parent in ((self.m.shape_transform,self.m.shape_body),(self.m.joint_X_p,self.m.joint_parent)):
            wp.launch(world_anchors,len(array),[array,parent,self.frame,inverse],device=self.m.device)

    def begin(self):
        wp.launch(frame_from_body,1,[self.s0.body_q,self.body,self.frame],device=self.m.device)
        self.transform(1)

    def end(self):
        self.transform(0)
        for array,original in self.reference:
            wp.copy(array,original)

    def rotation(self):
        from scipy.spatial.transform import Rotation
        return Rotation.from_quat(self.frame.numpy()[0,3:]).as_matrix()
