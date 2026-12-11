"""Time-aligned hydro diagnostics; no state or force mutations."""
import numpy as np
from scipy.spatial.transform import Rotation

def snapshot(s):
 return (s.body_q.numpy().copy(),s.body_qd.numpy().copy(),s.joint_q.numpy().copy(),s.joint_qd.numpy().copy())

class Audit:
 def __init__(self,m,info,grasp):
  self.grasp=grasp;self.obj=info['object_body'] if grasp else info['indenter_body']
  self.hosts=[x[0] for x in info['localframes']] if grasp else [info['host_body']]
  self.com=m.body_com.numpy().copy();self.inertia=m.body_inertia.numpy().copy();self.mass=float(m.body_mass.numpy()[self.obj]);self.steps=[];self.prevel=[];self.postvel=[]
 def step(self,pre,post,rows):
  q,v,_,_=pre;q1,v1,_,_=post;rot=Rotation.from_quat(q[:,3:]).as_matrix();rot1=Rotation.from_quat(q1[:,3:]).as_matrix()
  com=q[:,:3]+np.einsum('bij,bj->bi',rot,self.com);com1=q1[:,:3]+np.einsum('bij,bj->bi',rot1,self.com)
  self.steps.append((q1[self.obj].copy(),v1[self.obj].copy(),com[self.obj].copy(),com1[self.obj].copy()))
  if not rows:return
  pos=np.asarray([r[1] for r in rows]);ids=np.asarray([self.hosts[r[0]] for r in rows]);obj=self.obj
  before=v[ids,:3]+np.cross(v[ids,3:],pos-com[ids])-v[obj,:3]-np.cross(v[obj,3:],pos-com[obj])
  after=v1[ids,:3]+np.cross(v1[ids,3:],pos-com1[ids])-v1[obj,:3]-np.cross(v1[obj,3:],pos-com1[obj])
  self.prevel.append(before);self.postvel.append(after)
 def finish(self,arr,native,scene):
  arr.update(contact_effective_mu=np.asarray([r[9] for r in native]).reshape(-1,2),contact_relative_velocity_sensor_minus_object_pre_m_s=np.concatenate(self.prevel) if self.prevel else np.empty((0,3)),contact_relative_velocity_sensor_minus_object_post_m_s=np.concatenate(self.postvel) if self.postvel else np.empty((0,3)),object_body_q_post=np.asarray([x[0] for x in self.steps]),object_body_qd_post=np.asarray([x[1] for x in self.steps]),object_com_world_m=np.asarray([x[2] for x in self.steps]),object_com_post_world_m=np.asarray([x[3] for x in self.steps]))
  scene.update(indenter_body=self.obj,object_mass_kg=self.mass,object_com_local_m=self.com[self.obj].tolist(),object_inertia_local_kg_m2=self.inertia[self.obj].tolist())

def finalize(arr,index):
 units={'body_q':'translation m + xyzw quaternion','body_qd':'COM linear m/s + angular rad/s','phase':'enum','joint_q':'m or rad by joint type','joint_qd':'m/s or rad/s by joint type','world_from_sensor':'rotation + translation m','contact_frame':'dimensionless','contact_effective_mu':'dimensionless','object_body_q_post':'translation m + xyzw quaternion','object_body_qd_post':'COM linear m/s + angular rad/s'}
 for k,v in arr.items():
  if k not in units:
   if 'torque' in k:unit='N*m'
   elif k.endswith('_m_s'):unit='m/s'
   elif k.endswith('_N'):unit='N'
   elif k.endswith('_m'):unit='m'
   elif k.endswith('_s'):unit='s'
   elif 'buffer_counts' in k:unit='count'
   else:unit='index'
  else:unit=units[k]
  index['fields'][k]={'availability':'diagnostic' if k.startswith(('command_','controller_','object_momentum')) else 'native','shape':list(v.shape),'dtype':str(v.dtype),'unit':unit,'source_api':'Newton state / MJWarp solved contacts; effective friction from actual contact.friction'}
 index['schema']='native-index-hydro-2'
 index['semantics']={'snapshot':'body_q/body_qd/world_from_sensor at time_s before integration; contacts solved for interval [time_s,time_s+dt]','surface':'hydro_native_indices directly index matching time_s and world_from_sensor','post_state':'object_body_q_post and object_body_qd_post at time_s+dt','friction':'effective two tangential coefficients from MJWarp contact.friction after native hydro reduction scaling','relative_velocity':'world point velocity of sensor minus target, COM aware, same pre-step contact point; post velocity uses post COM','readout_noise':False}
 index['hydroelastic_patch_export']='native HydroelasticSDF.get_contact_surface at time_s'
