"""Common translation of the ENTIRE solve, not object/particle pose following.

Freeze an origin for one timestep. Translate all world-space state/history,
static shapes and world joint anchors by the same amount; run unchanged Newton
physics; transform positions back. Velocities, forces, orientations, local bond
anchors, material and motor commands are untouched. This avoids losing tiny
rigid-body Newton corrections when adding them to centimetre-scale float32 poses.
"""
import warp as wp


@wp.kernel
def get_origin(q:wp.array[wp.transform],body:int,origin:wp.array[wp.vec3]):
    origin[0]=wp.transform_get_translation(q[body])


@wp.kernel
def shift_pose(q:wp.array[wp.transform],origin:wp.array[wp.vec3],sign:float):
    i=wp.tid();v=q[i]
    q[i]=wp.transform(wp.transform_get_translation(v)+sign*origin[0],wp.transform_get_rotation(v))


@wp.kernel
def shift_point(x:wp.array[wp.vec3],origin:wp.array[wp.vec3],sign:float):
    i=wp.tid();x[i]+=sign*origin[0]


@wp.kernel
def shift_world_anchor(q:wp.array[wp.transform],parent:wp.array[int],origin:wp.array[wp.vec3],sign:float):
    i=wp.tid()
    if parent[i]<0:
        v=q[i];q[i]=wp.transform(wp.transform_get_translation(v)+sign*origin[0],wp.transform_get_rotation(v))


class FloatingOrigin:
    def __init__(self,model,solver,s0,s1,body):
        self.m=model;self.s=solver;self.s0=s0;self.s1=s1;self.body=body
        self.origin=wp.zeros(1,dtype=wp.vec3,device=model.device)
        self.poses=self.unique([model.body_q,s0.body_q,s1.body_q,solver.body_q_prev,solver.body_inertia_q])
        self.points=self.unique([model.particle_q,s0.particle_q,s1.particle_q,solver.particle_q_prev,solver.inertia])
        # Fixed reference geometry must not accumulate round-trip rounding drift.
        self.reference=[(a,wp.clone(a)) for a in
            (model.body_q,model.particle_q,model.shape_transform,model.joint_X_p)]

    @staticmethod
    def unique(arrays):
        return list({a.ptr:a for a in arrays if a is not None}.values())

    def shift(self,sign):
        for q in self.poses:wp.launch(shift_pose,len(q),[q,self.origin,sign],device=self.m.device)
        for x in self.points:wp.launch(shift_point,len(x),[x,self.origin,sign],device=self.m.device)
        for q,parent in [(self.m.shape_transform,self.m.shape_body),(self.m.joint_X_p,self.m.joint_parent)]:
            wp.launch(shift_world_anchor,len(q),[q,parent,self.origin,sign],device=self.m.device)

    def begin(self):
        wp.launch(get_origin,1,[self.s0.body_q,self.body,self.origin],device=self.m.device)
        self.shift(-1.)

    def end(self):
        self.shift(1.)
        for a,original in self.reference:wp.copy(a,original)
        # Contact readout positions were generated in the local solve frame.
        if self.s.sample_point is not None:
            wp.launch(shift_point,len(self.s.sample_point),[self.s.sample_point,self.origin,1.],device=self.m.device)
