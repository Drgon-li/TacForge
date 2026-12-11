"""Newton rigid/spring fixtures and CPU or MJWarp stepping.

CPU is a declared Newton.SolverMuJoCo verification backend. It cannot consume
Newton's external hydroelastic contacts and never silently falls back to point
contacts for a hydroelastic request. Solver force buffers known to be unused
are never read as force truth.
"""
import importlib
from pathlib import Path
import sys
import time
import numpy as np
from scipy.spatial.transform import Rotation
from ..config import PROJECT
from ..geometry import parts, volume, lower_z
from ..record import Recorder

def vendor():
    p=PROJECT/"fem_pad"
    sys.path.insert(0,str(p))
    return importlib.import_module("model")

def smooth(u): return u*u*u*(10+u*(-15+6*u))

def command(t,p):
    gap=p["initial_gap_m"];depth=p["depth_m"]
    durations=[p[k] for k in ("settle_s","approach_s","hold_s","unload_s","release_s")]
    if t<durations[0]: return "pre_contact",0.
    t-=durations[0]
    if t<durations[1]: return "approach",-(gap+depth)*smooth(t/durations[1])
    t-=durations[1]
    if t<durations[2]: return "hold",-(gap+depth)
    t-=durations[2]
    if t<durations[3]: return "unload",-(gap+depth)*(1-smooth(t/durations[3]))
    return "post_release",0.


def attach_discrete(b,cfg,host,localorigin,localbasis,first_element=0):
    """Shared sensor constructor for press and BOTH grasp fingers."""
    import newton,warp as wp
    method=cfg["method"];uv=np.asarray(cfg["layout"]["uv_m"]);size=np.asarray(cfg["layout"]["size_uvn_m"])
    localquat=Rotation.from_matrix(localbasis).as_quat()
    scene=[];all_sensor=[];joints=[];ball_bodies=[]
    sensor_cfg=newton.ModelBuilder.ShapeConfig(mu=cfg["contact"]["mu"],ke=cfg["contact"]["ke_n_m"],kd=cfg["contact"]["kd_ns_m"],
        density=0.,margin=cfg["contact"]["margin_m"],has_particle_collision=False)
    if method=="rigid":sensor_cfg.gap=cfg["contact"]["collision_gap_m"]
    if method=="hydroelastic":
        sensor_cfg.gap=cfg["hydroelastic"]["collision_gap_m"];sensor_cfg.is_hydroelastic=True;sensor_cfg.kh=cfg["hydroelastic"]["kh_n_m3"];sensor_cfg.sdf_target_voxel_size=cfg["hydroelastic"]["sdf_target_voxel_size_m"];sensor_cfg.sdf_narrow_band_range=tuple(cfg["hydroelastic"]["sdf_narrow_band_m"])
    if method in ("rigid","hydroelastic"):
        grid=cfg.get("array",{}).get("grid_uv",[1,1]);n0,n1=grid
        span=size[:2]/grid
        for row in range(n1):
            for col in range(n0):
                i=first_element+row*n0+col;point=localorigin+localbasis@np.array([(col-(n0-1)/2)*span[0],(row-(n1-1)/2)*span[1],-size[2]/2])
                sid=b.add_shape_box(host,xform=wp.transform(point,wp.quat(*localquat)),hx=float(span[0]/2),hy=float(span[1]/2),hz=float(size[2]/2),cfg=sensor_cfg,label=f"sensor_element_{i:03d}")
                all_sensor.append(sid)
                scene.append({"type":"box","body":host,"position":point.tolist(),"quat_xyzw":localquat.tolist(),"half":[span[0]/2,span[1]/2,size[2]/2],"role":"sensor","element":i})
    else:
        mech=cfg["mechanics"];sensor_cfg.density=mech["mass_kg"]/(4*np.pi*mech["radius_m"]**3/3)
        for i,xy in enumerate(uv,first_element):
            point=localorigin+localbasis@np.array([*xy,-mech["radius_m"]])
            ball=b.add_link(label=f"sensor_ball_{i:03d}")
            ball_bodies.append(ball)
            joint=b.add_joint_prismatic(host,ball,parent_xform=wp.transform(point,wp.quat(*localquat)),axis=(0.,0.,1.),
                target_pos=0.,target_ke=mech["k_n_m"],target_kd=mech["c_ns_m"],limit_lower=mech["travel_range_m"][0],limit_upper=mech["travel_range_m"][1],
                armature=mech["armature_kg"],label=f"sensor_slide_{i:03d}")
            joints.append(joint)
            sid=b.add_shape_sphere(ball,radius=mech["radius_m"],cfg=sensor_cfg,label=f"sensor_element_{i:03d}")
            all_sensor.append(sid);scene.append({"type":"sphere","body":ball,"position":[0,0,0],"quat_xyzw":[0,0,0,1],"radius":mech["radius_m"],"role":"sensor","element":i})
    return scene,all_sensor,joints,ball_bodies

def build(plan,device):
    import newton
    import warp as wp
    from newton._src.geometry.flags import ShapeFlags
    cfg,p=plan["sensor"],plan["protocol"];method=cfg["method"]
    if method=="hydroelastic" and device=="cpu":
        raise NotImplementedError("Installed Newton CPU MuJoCo step ignores external contacts; hydroelastic requires admitted MJWarp GPU run")
    wp.init()
    with wp.ScopedDevice(device):
        b=newton.ModelBuilder(gravity=-9.81)
        uv=np.asarray(cfg["layout"]["uv_m"]);size=np.asarray(cfg["layout"]["size_uvn_m"])
        scene=[];all_sensor=[];joints=[];ball_bodies=[];robot_targets=None;host=0
        host=b.add_link(label="standalone_sensor_host")
        joints.append(b.add_joint_fixed(-1,host,label="standalone_host_fixed"))
        origin=np.zeros(3);basis=np.eye(3);localorigin=np.zeros(3);localbasis=np.eye(3)
        localquat=Rotation.from_matrix(localbasis).as_quat()
        scene,all_sensor,sensor_joints,ball_bodies=attach_discrete(b,cfg,host,localorigin,localbasis)
        joints.extend(sensor_joints)
        if joints:b.add_articulation(joints,label="sensor_articulation")
        qrot=Rotation.from_matrix(basis).as_quat();indenter_origin=origin+basis@np.array([*p["offset_uv_m"],p["initial_gap_m"]-lower_z(p["shape"])])
        body=b.add_link(label="indenter")
        j=b.add_joint_prismatic(-1,body,parent_xform=wp.transform(indenter_origin,wp.quat(*qrot)),axis=(0.,0.,1.),target_pos=0.,
            target_ke=p["control_ke_n_m"],target_kd=p["control_kd_ns_m"],limit_lower=-.01,limit_upper=.01,effort_limit=p["control_force_limit_n"],label="indenter_guide")
        b.add_articulation([j],label="indenter_articulation")
        shape_parts=parts(p["shape"]);rho=p["indenter_mass_kg"]/sum(volume(x) for x in shape_parts)
        target_cfg=newton.ModelBuilder.ShapeConfig(mu=cfg["contact"]["mu"],ke=cfg["contact"]["ke_n_m"],kd=cfg["contact"]["kd_ns_m"],density=rho,margin=cfg["contact"]["margin_m"],has_particle_collision=False)
        if method=="rigid":target_cfg.gap=cfg["contact"]["collision_gap_m"]
        if method=="hydroelastic":
            target_cfg.gap=cfg["hydroelastic"]["collision_gap_m"];target_cfg.is_hydroelastic=True;target_cfg.kh=cfg["hydroelastic"]["kh_n_m3"];target_cfg.sdf_target_voxel_size=cfg["hydroelastic"]["sdf_target_voxel_size_m"];target_cfg.sdf_narrow_band_range=tuple(cfg["hydroelastic"]["sdf_narrow_band_m"])
        for k,part in enumerate(shape_parts):
            transform=wp.transform(part["position"],wp.quat(*part.get("quat_xyzw",[0,0,0,1])));typ=part["type"]
            if typ=="box":b.add_shape_box(body,xform=transform,hx=part["half"][0],hy=part["half"][1],hz=part["half"][2],cfg=target_cfg,label=f"target_{k}")
            elif typ=="sphere":b.add_shape_sphere(body,xform=transform,radius=part["radius"],cfg=target_cfg,label=f"target_{k}")
            elif typ=="cylinder":b.add_shape_cylinder(body,xform=transform,radius=part["radius"],half_height=part["half_height"],cfg=target_cfg,label=f"target_{k}")
            else:
                mesh=newton.Mesh(part["vertices"],part["triangles"])
                if method=="hydroelastic":mesh.build_sdf(target_voxel_size=cfg["hydroelastic"]["sdf_target_voxel_size_m"],narrow_band_range=tuple(cfg["hydroelastic"]["sdf_narrow_band_m"]))
                import copy
                mesh_cfg=copy.copy(target_cfg)
                if method=="hydroelastic":
                    mesh_cfg.sdf_target_voxel_size=None;mesh_cfg.sdf_narrow_band_range=(-0.1,0.1)
                b.add_shape_mesh(body,xform=transform,mesh=mesh,cfg=mesh_cfg,label=f"target_{k}")
            scene.append(part|{"body":body,"quat_xyzw":part.get("quat_xyzw",[0,0,0,1]),"role":"indenter"})
        m=b.finalize(device=device);s0,s1=m.state(),m.state();control=m.control()
        if ball_bodies:
            # The installed builder clamps very small sphere inertias even
            # when SPD. Restore ONLY our authored sphere tensors BEFORE
            # constructing the solver; keep every structural validation.
            inertia=m.body_inertia.numpy();inverse=m.body_inv_inertia.numpy();mass=m.body_mass.numpy()
            value=cfg["mechanics"]["rotational_inertia_kg_m2"]
            if value<=0 or not np.allclose(mass[ball_bodies],cfg["mechanics"]["mass_kg"],rtol=1e-6,atol=0):raise ValueError("Sphere mass/inertia mismatch")
            inertia_before=inertia[ball_bodies].copy()
            for bid in ball_bodies:inertia[bid]=np.eye(3)*value;inverse[bid]=np.eye(3)/value
            m.body_inertia.assign(inertia);m.body_inv_inertia.assign(inverse)
        newton.eval_fk(m,m.joint_q,m.joint_qd,s0)
        pipe=None
        if method=="hydroelastic":
            from newton.geometry import HydroelasticSDF
            pipe=newton.CollisionPipeline(m,rigid_contact_max=cfg["hydroelastic"]["rigid_contact_max"],reduce_contacts=cfg["hydroelastic"]["reduce_contacts"],
                sdf_hydroelastic_config=HydroelasticSDF.Config(output_contact_surface=True,reduce_contacts=cfg["hydroelastic"]["reduce_contacts"],anchor_contact=True,moment_matching=True,pre_prune_contacts=False,mc_edge_clamp_min=cfg["hydroelastic"].get("mc_edge_clamp_min",.02),
                    buffer_fraction=cfg["hydroelastic"]["buffer_fraction"],buffer_mult_iso=cfg["hydroelastic"]["buffer_mult_iso"],buffer_mult_contact=cfg["hydroelastic"]["buffer_mult_contact"]))
        else:pipe=newton.CollisionPipeline(m,rigid_contact_max=max(1024,8*len(all_sensor)))
        contacts=pipe.contacts()
        capacity=cfg["hydroelastic"]["rigid_contact_max"] if method=="hydroelastic" else max(1024,8*len(all_sensor))
        solver=newton.solvers.SolverMuJoCo(m,use_mujoco_cpu=device=="cpu",use_mujoco_contacts=(device=="cpu" or method=="spring_balls"),solver="newton",integrator="implicitfast",cone="elliptic",
            iterations=cfg["solver"]["iterations"],tolerance=cfg["solver"].get("tolerance",1e-8),ls_tolerance=cfg["solver"].get("ls_tolerance",.01),nconmax=capacity,njmax=4*capacity,skip_visual_only_geoms=False,impratio=cfg["solver"]["impratio"])
        if method=="hydroelastic":
            from .hydro_units import install
            install(solver,contacts,cfg["hydroelastic"]["effective_pressure_viscosity_n_s_m3"]/(cfg["hydroelastic"]["kh_n_m3"]*.5),dt_s=cfg["solver"]["dt_s"],tangent_law=cfg["hydroelastic"].get("tangent_law","legacy"))
        info={"element_count":len(all_sensor),"host_body":host,"indenter_body":body,"guide_q_index":int(m.joint_q_start.numpy()[j]),
              "sensor_origin_local_m":localorigin,"sensor_basis_local":localbasis,"scene":scene,"shape_ids":all_sensor,
              "body_labels":m.body_label,"shape_labels":m.shape_label,"robot_targets":robot_targets}
        info["effective_properties"]={"geom_margin_m":solver.mj_model.geom_margin.tolist(),"body_mass_kg":solver.mj_model.body_mass.tolist(),"body_principal_inertia_kg_m2":solver.mj_model.body_inertia.tolist(),
              "joint_armature":solver.mj_model.dof_armature.tolist(),"actuator_gain":solver.mj_model.actuator_gainprm[:,0].tolist(),"actuator_bias":solver.mj_model.actuator_biasprm[:,:3].tolist(),
              "robot_damping_conversion":"effective 500; absolute in SolverMuJoCo, relative .01 in VBD 1.2", "sphere_tensor_restored_before_solver":bool(ball_bodies),
              "sphere_inertia_before_restore":inertia_before.tolist() if ball_bodies else None,"hydro_unit_adapter":getattr(solver,"hydro_unit_adapter",None)}
        if device!='cpu' and plan['protocol'].get('capture_solver_step'):
            from .gpu_step import install_exact_step,install_exact_collision
            info['step_execution']=install_exact_step(solver)
            if plan['protocol'].get('capture_collision') and cfg['method']=='hydroelastic':install_exact_collision(pipe)
        return m,solver,pipe,contacts,s0,s1,control,info

def frame(q,info):
    host=q[info["host_body"]];R=Rotation.from_quat(host[3:]).as_matrix()
    return host[:3]+R@info["sensor_origin_local_m"],R@info["sensor_basis_local"]

def solved_contacts(solver,origin,basis):
    import mujoco
    from .contact_readback import read_contacts
    m=solver.mj_model
    if not hasattr(solver,"_itf_geom_shape_labels"):
        if solver.newton_shape_to_mjc_geom is None:solver._create_inverse_shape_mapping()
        mapping=solver.newton_shape_to_mjc_geom.numpy().reshape(-1)
        solver._itf_geom_shape_labels={int(g):solver.model.shape_label[i] for i,g in enumerate(mapping) if int(g)>=0}
    labels=solver._itf_geom_shape_labels
    all_contacts=read_contacts(solver);solver._itf_last_contacts=all_contacts
    rows=[]
    for contact_index,(g0,g1,dist,pos,frame,f) in enumerate(all_contacts):
        names=[labels.get(g,mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,g) or "") for g in (g0,g1)]
        sid=next((i for i,x in enumerate(names) if "sensor_element_" in x),None)
        if sid is None or "target_" not in names[1-sid]:continue
        force=frame.T@f[:3]*(1 if sid==1 else -1)
        torque=frame.T@f[3:]*(1 if sid==1 else -1)
        element=int(names[sid].split("sensor_element_")[1].split("/")[0].split("_")[0])
        rows.append((element,pos,frame,force,torque,dist,float(f[0]),g0,g1,solver._itf_native_mu[contact_index].copy() if not solver.use_mujoco_cpu else np.asarray(solver.mj_data.contact[contact_index].friction[:2]).copy()))
    return rows

def run(plan,output_root,device="cpu",steps=0):
    import warp as wp
    cfg,p=plan["sensor"],plan["protocol"]
    record=Recorder(output_root,plan,{"engine":"Newton", "solver":"SolverMuJoCo", "device":device,"collision_source":"Newton HydroelasticSDF" if cfg["method"]=="hydroelastic" else "Newton native CollisionPipeline" if cfg["method"]=="rigid" and device!="cpu" else "SolverMuJoCo native collision",
        "force_source":"mj_contactForce on CPU; public MJWarp contact_force with compact native export on GPU", "isaac_live":False})
    try:
        wall=time.monotonic();m,solver,pipe,c,s0,s1,ctl,info=build(plan,device)
        from ..record import json_write
        record.meta["effective_physics_properties"]=info["effective_properties"];json_write(record.path/"run.json",record.meta)
        dt=cfg["solver"]["dt_s"];expected=round(sum(p[k] for k in ("settle_s","approach_s","hold_s","unload_s","release_s"))/dt)
        count=min(steps or expected,expected);poses=[];jointq=[];jointqd=[];times=[];phases=[];commands=[];normals=[];vectors=[];frames=[];native=[];offsets=[0]
        hydro_points=[];hydro_depth=[];hydro_pairs=[];hydro_offsets=[0];hydro_buffer_counts=[];hydro_times=[];hydro_indices=[]
        target=ctl.joint_target_pos.numpy().copy();e=info["element_count"]
        from .hydro_audit import Audit,snapshot
        audit=Audit(m,info,False);body_velocities=[]
        for i in range(count):
            pre=snapshot(s0)
            ph,cmd=command(i*dt,p);target[info["guide_q_index"]]=cmd
            ctl.joint_target_pos.assign(target);s0.clear_forces()
            if cfg["method"]=="hydroelastic":
                pipe.collide(s0,c)
                hs=pipe.hydroelastic_sdf
                counts=[int(counter.numpy()[0]) for counter in hs.iso_buffer_counts]
                capacities=[int(buffer.shape[0]) for buffer in hs.iso_buffer_coords]
                if any(a>b for a,b in zip(counts,capacities)):raise RuntimeError(f"Hydroelastic iso buffer overflow: {counts} > {capacities}")
                if int(c.rigid_contact_count.numpy()[0])>c.rigid_contact_max:raise RuntimeError("Rigid contact buffer overflow")
                hydro_buffer_counts.append(counts)
                surface=pipe.hydroelastic_sdf.get_contact_surface()
                if surface is None:raise RuntimeError("Requested contact surface not available")
                face_count=int(surface.face_contact_count.numpy()[0])
                if face_count>surface.max_num_face_contacts:raise RuntimeError("Hydroelastic face buffer overflow")
                # Copy active slices: retaining views pins the ENTIRE worst-
                # case scratch buffer for every physics step and can exhaust
                # host memory once contact starts. Zero-count frames allocate
                # no scratch readback; bulk chunks avoid per-triangle objects.
                sample_surface=i%max(1,round(1./(cfg["readout"].get("surface_sample_hz",200.)*dt)))==0 or i==count-1
                if face_count and sample_surface:
                    hydro_points.append(surface.contact_surface_point.numpy()[:3*face_count].reshape((-1,3,3)).copy())
                    hydro_depth.append(surface.contact_surface_depth.numpy()[:face_count].copy())
                    hydro_pairs.append(surface.contact_surface_shape_pair.numpy()[:face_count].copy())
                if sample_surface:
                    hydro_offsets.append(hydro_offsets[-1]+face_count);hydro_times.append(i*dt);hydro_indices.append(i)
            if cfg["method"]=="rigid" and device!="cpu":pipe.collide(s0,c)
            solver.step(s0,s1,ctl,c,dt);s0,s1=s1,s0
            post=snapshot(s0);q=pre[0];origin,basis=frame(q,info);rows=solved_contacts(solver,origin,basis)
            if cfg["method"]=="hydroelastic" and i%300==0:print("HYDRO_DIAG",i,"native",int(c.rigid_contact_count.numpy()[0]),"solved_contacts",len(solver._itf_last_contacts),"rows",len(rows),flush=True)
            f=np.zeros((e,3));n=np.zeros(e)
            for r in rows:f[r[0]]+=r[3];n[r[0]]+=r[6]
            audit.step(pre,post,rows);body_velocities.append(pre[1])
            poses.append(q);jointq.append(pre[2]);jointqd.append(pre[3]);times.append(i*dt);phases.append(ph);commands.append(cmd);normals.append(n);vectors.append(f)
            T=np.eye(4);T[:3,:3]=basis;T[:3,3]=origin;frames.append(T);native.extend(rows);offsets.append(len(native))
            if i%500==0:print(f"STEP {i}/{count} {ph} native_contact_force={n.sum():.6g}N",flush=True)
        arr={"time_s":np.array(times),"phase":np.array(phases),"command_guide_m":np.array(commands),"body_q":np.array(poses),"joint_q":np.array(jointq),
             "joint_qd":np.array(jointqd),"world_from_sensor":np.array(frames),"element_normal_force_N":np.array(normals),"element_force_world_N":np.array(vectors),"contact_offsets":np.array(offsets,np.int64),"layout_uv_m":np.array(cfg["layout"]["uv_m"])}
        keys=[("contact_element",0,()),("contact_position_world_m",1,(3,)),("contact_frame",2,(3,3)),("contact_force_on_sensor_world_N",3,(3,)),("contact_torque_on_sensor_world_Nm",4,(3,)),("contact_dist_m",5,()),("contact_normal_force_N",6,()),("contact_geom0",7,()),("contact_geom1",8,())]
        for k,j,shape in keys:arr[k]=np.asarray([r[j] for r in native]).reshape((-1,)+shape)
        if cfg["method"]=="hydroelastic":
            arr.update(hydro_time_s=np.asarray(hydro_times),hydro_native_indices=np.asarray(hydro_indices,np.int64),hydro_face_offsets=np.asarray(hydro_offsets,np.int64),hydro_triangle_world_m=np.concatenate(hydro_points) if hydro_points else np.empty((0,3,3),np.float32),
                hydro_face_depth_m=np.concatenate(hydro_depth) if hydro_depth else np.empty(0,np.float32),hydro_shape_pair=np.concatenate(hydro_pairs) if hydro_pairs else np.empty((0,2),np.int32),hydro_buffer_counts=np.asarray(hydro_buffer_counts,np.int64))
        if cfg["method"]=="spring_balls":
            qids=[];mj=solver.mj_model
            import mujoco
            for i in range(e):
                jid=next(j for j in range(mj.njnt) if f"sensor_slide_{i:03d}" in (mujoco.mj_id2name(mj,mujoco.mjtObj.mjOBJ_JOINT,j) or ""))
                # Exported Newton and MuJoCo dof orders must agree before indexing.
                qids.append(int(mj.jnt_qposadr[jid]))
            # Read state coordinates through original Newton joint labels, not MJ dof order.
            nj=[j for j,x in enumerate(m.joint_label) if "sensor_slide_" in x]
            nids=m.joint_q_start.numpy()[nj]
            travel=arr["joint_q"][:,nids]
            arr["ball_travel_m"]=travel
            pre=np.flatnonzero(arr["phase"]=="pre_contact")
        units={"time_s":"s","phase":"enum","command_guide_m":"m","body_q":"translation m + xyzw quaternion","joint_q":"m or rad by joint type","joint_qd":"m/s or rad/s by joint type","world_from_sensor":"rotation + translation m","element_normal_force_N":"N","element_force_world_N":"N","contact_offsets":"index","layout_uv_m":"m","contact_element":"index","contact_position_world_m":"m","contact_frame":"dimensionless","contact_force_on_sensor_world_N":"N","contact_torque_on_sensor_world_Nm":"N*m","contact_dist_m":"m","contact_normal_force_N":"N","contact_geom0":"index","contact_geom1":"index","ball_travel_m":"m"}
        units.update(hydro_time_s="s",hydro_native_indices="index",hydro_face_offsets="index",hydro_triangle_world_m="m",hydro_face_depth_m="m",hydro_shape_pair="index",hydro_buffer_counts="count")
        index={"schema":"native-index-1","fields":{k:{"availability":"native","shape":list(v.shape),"dtype":str(v.dtype),"unit":units[k],"source_api":"Newton State / native solved contact_force export / explicit protocol","valid_mask":"all","primary_raw":True} for k,v in arr.items()},
            "semantics":{"element_force":"exact solver contact identity sum", "contact_force":"force on sensor side", "contact_time":"time_s-dt_s; force evaluation before final integration", "world_from_sensor":"post-step Newton body state", "readout_noise":False},
            "unsupported":["intrinsic_volume_deformation","native_pressure_field"],"hydroelastic_patch_export":"native HydroelasticSDF.get_contact_surface; detection time=time_s-dt_s" if cfg["method"]=="hydroelastic" else "not applicable"}
        normal=arr["element_normal_force_N"].sum(1);hold=arr["phase"]=="hold";release=arr["phase"]=="post_release"
        checks={"finite":all(np.isfinite(v).all() for v in arr.values() if np.issubdtype(v.dtype,np.number)),"monotonic_time":bool(np.all(np.diff(arr["time_s"])>0)),
                "full_protocol":count==expected,"loaded_hold":bool(hold.any() and normal[hold].max()>0),"release_contact_zero":bool(release.any() and normal[release][-1]<1e-8),
                "identity_force_sum":bool(np.isclose(arr["contact_normal_force_N"].sum(),normal.sum(),rtol=1e-10,atol=1e-10)),("no_solver_warnings" if solver.use_mujoco_cpu else "native_contact_buffers_within_capacity"):bool(not solver.mj_data.warning.number.any()) if solver.use_mujoco_cpu else True}
        steady=np.flatnonzero(hold);steady=steady[len(steady)//2:]
        hold_cv=float(normal[steady].std()/max(normal[steady].mean(),1e-12)) if len(steady) else None
        if cfg["method"]=="rigid":checks["steady_hold_cv_below_1pct"]=bool(hold_cv is not None and hold_cv<.01);checks["no_hold_contact_dropout"]=bool(len(steady) and normal[steady].min()>.5*normal[steady].mean())
        result={"hold_force_cv":hold_cv,"execution_complete":True,"steps":count,"expected_steps":expected,"checks":checks,"engineering_checks_passed":all(checks.values()),
                "physics_acceptance":"PENDING_REVIEW","native_contact_records":len(native),"peak_normal_force_N":float(normal.max()),"wall_s":time.monotonic()-wall,
                "warning_counts":solver.mj_data.warning.number.tolist() if solver.use_mujoco_cpu else None,"warning_counts_availability":"native" if solver.use_mujoco_cpu else "unsupported by MJWarp; finite state and native capacity checked","sensor_config_hash":cfg["sensor_config_hash"],"isaac_rendered":False,"precontact_reference_index":int(np.flatnonzero(arr["phase"]=="pre_contact")[-1]) if np.any(arr["phase"]=="pre_contact") else None}
        scene={"body_labels":info["body_labels"],"sensor_shape_ids":info["shape_ids"],"shapes":info["scene"],"layout":cfg["layout"],"fixture":p["scenario"],"native_state":"native.npz:body_q","physics_rerun_for_render":False}
        arr["body_qd"]=np.asarray(body_velocities)
        audit.finish(arr,native,scene)
        from .hydro_audit import finalize
        finalize(arr,index)
        return record.finish(arr,index,result,scene)
    except Exception as exc:
        record.fail(exc);raise
