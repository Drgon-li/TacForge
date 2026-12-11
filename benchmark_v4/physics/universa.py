"""Universa80 geometry adapters around the inherited Newton contact laws.

Rigid BOX tiles and spherical DOFs are declared discrete surface proxies.
Hydroelastic uses the complete non-convex CAD SDF. FEM uses a CAD-derived,
envelope-conforming volume mesh with recorded approximation error, never a flat pad.
"""
import numpy as np
from dataclasses import dataclass
from benchmark_v4.data.pilot import Scenario, smooth
from benchmark_v4.data.sensor_contract import sensor_definition
from benchmark_v4.data.sensor_asset import mesh_triangles
from benchmark_v4.data.universa_geometry import volume_mesh

METHODS = ('rigid', 'spring_balls', 'flex', 'hydroelastic')

@dataclass(frozen=True)
class FlatCase(Scenario):
    protocol: str = 'sdk031'
    head_key: str = 'flat'

    @property
    def contact_half_height_m(self):
        return self.radius_m if self.shape=='sphere' else self.size_m[2]/2

    def metadata(self):
        m=super().metadata()
        m['protocol']=self.protocol
        if self.head_key!='flat':
            from benchmark_v4.data.universa_heads import parts
            m['indenter_parts']=parts(self)
            m['indenter_geometry_source']='data/universa_heads.py; same primitive union for all six methods'
        m['head_key']=self.head_key
        m['timeline']=(dict(settle=[0,.03],load=[.03,.11],hold=[.11,.19],unload=[.19,.27],release=[.27,.31])
                       if self.protocol=='sdk031' else dict(settle=[0,.5],load=[.5,.8],hold=[.8,1.95],unload=[1.95,2.15],release=[2.15,2.4]))
        return m

def press_case(head='flat',protocol='sdk031'):
    from benchmark_v4.data.universa_heads import parameters
    if protocol not in ('sdk031','long24'):raise ValueError(protocol)
    if head=='flat':
        return FlatCase('universa80_flat_sdk031_v2' if protocol=='sdk031' else 'universa80_flat_v1','A1',shape='flat',size_m=(.010,.008,.002),depth_m=.0001,duration_s=.31 if protocol=='sdk031' else 2.4,protocol=protocol)
    # One common new-head position at an existing high-terrace taxel center.
    # Fixed for ALL new heads and ALL methods, declared before simulations.
    return FlatCase('universa80_'+head+'_'+protocol+'_v1','A1',**parameters(head),uv_m=(-.00125,.00125),depth_m=.0001,duration_s=.31 if protocol=='sdk031' else 2.4,protocol=protocol,head_key=head)

def flat_case(protocol='sdk031'):
    return press_case('flat',protocol)

def command(case,t):
    p=case.metadata()['timeline'];a,da=smooth(t,p['load'][0],np.diff(p['load'])[0]);b,db=smooth(t,p['unload'][0],np.diff(p['unload'])[0])
    return np.r_[case.uv_m,.0004-(.0004+case.depth_m)*(a-b)],np.array([0.,0.,(.0004+case.depth_m)*(db-da)])

def plan(method, case):
    from isaac_tacforge.config import scenario_plan, digest
    from isaac_tacforge.profiles import apply_profile
    if method not in METHODS:
        raise ValueError(method)
    result = scenario_plan('standalone_press80', method, rigid_grid=(8, 10))
    if method == 'spring_balls':
        result = apply_profile(result, 'spring_radius_v15_candidate')
    if method == 'hydroelastic':
        result = apply_profile(result, 'hydro_v37')
        result['sensor']['hydroelastic'].update(reduce_contacts=False, rigid_contact_max=32768, anchor_contact=False, moment_matching=False)
    definition = sensor_definition()
    cfg, p = result['sensor'], result['protocol']
    cfg['layout'].update(name='universa80', count=80, uv_m=definition['layout']['uv_m'], size_uvn_m=[.028,.034,.003],
                         layout_hash=digest(definition['layout']['uv_m']), surface_xyz_m=definition['layout']['surface_xyz_m'])
    cfg['asset'] = dict(sensor_id='universa80', mesh_sha256={k:v['sha256'] for k,v in definition['meshes'].items()},
                       reference='supplied housing and silicone CAD', material_calibrated=False)
    cfg['geometry_representation'] = dict(rigid='80 flat BOX tops at CAD-projected taxel heights; texture within each tile unresolved',
        spring_balls='80 axial spheres at CAD-projected taxel heights; neither continuous rubber nor literal texture bumps',
        flex='CAD-envelope column mesh, 0.5mm lattice and 6 layers; texture walls approximated; error saved',
        hydroelastic='original non-convex STL baked into Newton mesh SDF, inherited voxel resolution')[method]
    if method == 'flex':
        cfg['mesh'].update(spacing_m=.0005, layers=6)
    cfg.pop('sensor_config_hash', None)
    cfg['sensor_config_hash'] = digest(cfg)
    from benchmark_v4.physics.isaac import geometry
    from benchmark_v4.data.pilot import half_height
    p.update(scenario='universa80_flat', shape=case.shape, geometry_parts=geometry(case), half_height_m=half_height(case),
             offset_uv_m=list(case.uv_m), common_scenario=case.metadata(), nominal_surface_z_m=0., gravity_mps2=[0,0,0],
             control_ke_n_m=1e6, control_kd_ns_m=2*np.sqrt(1e6*.05), control_force_limit_n=1000.,
             capture_solver_step=False, capture_collision=False,
             execution_policy='uncaptured single environment; no unverified CUDA Graph')
    timeline=case.metadata()['timeline']
    for key,phase in [('settle_s','settle'),('approach_s','load'),('hold_s','hold'),('unload_s','unload'),('release_s','release')]:
        p[key]=float(np.diff(timeline[phase])[0])
    result['scenario_hash'] = digest(p)
    return result

def attach_discrete(b, cfg, host, origin, basis):
    import newton, warp as wp
    from scipy.spatial.transform import Rotation
    method = cfg['method']
    q = Rotation.from_matrix(basis).as_quat()
    sc = newton.ModelBuilder.ShapeConfig(mu=cfg['contact']['mu'], ke=cfg['contact']['ke_n_m'], kd=cfg['contact']['kd_ns_m'],
                                        density=0., margin=cfg['contact']['margin_m'], has_particle_collision=False)
    scene, shapes, joints, balls = [], [], [], []
    surface = np.asarray(cfg['layout']['surface_xyz_m'])
    if method == 'hydroelastic':
        hc = cfg['hydroelastic']
        sc.gap=hc['collision_gap_m'];sc.is_hydroelastic=True;sc.kh=hc['kh_n_m3']
        a = mesh_triangles(sensor_definition(), 'silicone')
        v, f = np.unique(a.reshape(-1,3), axis=0, return_inverse=True)
        mesh = newton.Mesh(v, f.astype(np.int32), compute_inertia=False)
        mesh.build_sdf(target_voxel_size=hc['sdf_target_voxel_size_m'], narrow_band_range=tuple(hc['sdf_narrow_band_m']))
        sc.sdf_target_voxel_size=None
        shapes.append(b.add_shape_mesh(host, xform=wp.transform(origin,wp.quat(*q)), mesh=mesh, cfg=sc, label='sensor_element_000'))
        scene.append(dict(type='mesh', body=host, position=np.asarray(origin).tolist(), quat_xyzw=q.tolist(),
                          vertices=v.tolist(), triangles=f.reshape(-1,3).tolist(), role='sensor',element=0))
    else:
        compound_sites = []
        for i, xyz in enumerate(surface):
            if method == 'rigid':
                sc.gap=cfg['contact']['collision_gap_m']
                half=np.array([.00125,.00125,.001])
                point=origin+basis@(xyz-[0,0,half[2]])
                sid=b.add_shape_box(host,xform=wp.transform(point,wp.quat(*q)),hx=half[0],hy=half[1],hz=half[2],cfg=sc,label=f'sensor_element_{i:03d}')
                scene.append(dict(type='box',body=host,position=point.tolist(),quat_xyzw=q.tolist(),half=half.tolist(),role='sensor',element=i))
            else:
                mc=cfg['mechanics'];r=mc['radius_m']
                n=mc.get('contact_subspheres_per_taxel',1)
                if n not in (1,4):
                    raise ValueError('supported spring proxy has one or four spheres per taxel')
                sc.density=mc['mass_kg']/(n*4*np.pi*r**3/3)
                point=origin+basis@(xyz-[0,0,r]);ball=b.add_link(label=f'sensor_ball_{i:03d}');balls.append(ball)
                joints.append(b.add_joint_prismatic(host,ball,parent_xform=wp.transform(point,wp.quat(*q)),axis=(0.,0.,1.),
                    target_pos=0.,target_ke=mc['k_n_m'],target_kd=mc['c_ns_m'],limit_lower=mc['travel_range_m'][0],
                    limit_upper=mc['travel_range_m'][1],armature=mc['armature_kg'],label=f'sensor_slide_{i:03d}'))
                offsets = [(0.,0.,0.)] if n==1 else [(x,y,0.) for x in (-r,r) for y in (-r,r)]
                for j, local in enumerate(offsets):
                    label=f'sensor_element_{i:03d}' + (f'_sphere{j}' if n==4 else '')
                    sid=b.add_shape_sphere(ball,xform=wp.transform(local,wp.quat_identity()),
                                           radius=r,cfg=sc,label=label)
                    scene.append(dict(type='sphere',body=ball,position=list(local),quat_xyzw=[0,0,0,1],
                        radius=r,role='sensor',element=i))
                    shapes.append(sid)
                    if n==4:
                        compound_sites.append((sid,ball,xyz[:2]+np.asarray(local[:2])))
                continue
            shapes.append(sid)
        if compound_sites:
            # Axial-only neighboring taxels are independently sprung. Tangent
            # side-by-side proxies may touch numerically without an indenter.
            from scipy.spatial import cKDTree
            xy = np.asarray([x[2] for x in compound_sites])
            for a, z in sorted(cKDTree(xy).query_pairs(2*r+1e-8)):
                sid_a, body_a, _ = compound_sites[a]
                sid_z, body_z, _ = compound_sites[z]
                if body_a != body_z:
                    b.add_shape_collision_filter_pair(sid_a,sid_z)
    return scene,shapes,joints,balls

def attach_fem(builder, link_ids, poses, cfg, base):
    import warp as wp
    if len(link_ids) != 1:
        raise ValueError('single standalone Universa anchor only; gripper not yet admitted')
    g=volume_mesh(cfg['mesh']['spacing_m'], cfg['mesh']['layers'])
    x=g['points_m'];tet=g['tetrahedra'];start=builder.particle_count;link=link_ids[0]
    E=cfg['material']['young_pa'];nu=cfg['material']['poisson'];rho=cfg['material']['density_kg_m3']
    builder.add_soft_mesh(pos=wp.vec3(0.),rot=wp.quat_identity(),scale=1.,vel=wp.vec3(0.),vertices=x.tolist(),indices=tet.ravel().tolist(),
        density=rho,k_mu=E/(2*(1+nu)),k_lambda=E*nu/((1+nu)*(1-2*nu)),k_damp=0.,particle_radius=cfg['contact']['particle_radius_m'])
    # No artificial flat support or remapping to the old 92-channel coordinates.
    rest=np.asarray(builder.particle_q,float);bottom=g['bottom_ids']+start;top=g['top_ids']+start
    cfg['mesh']['surface_approximation']={k:g[k] for k in ('representation','surface_centroid_error_max_m','surface_centroid_error_rms_m')}
    return dict(rest=rest,tet=tet+start,pad_tri=g['top_triangles']+start,bottom=bottom,top=top[None,:],
        bond_body=np.full(len(bottom),link),anchors=rest[bottom].copy(),areas=g['bottom_area_m2'],material=rest.copy(),
        owner=np.r_[np.full(start,-1),np.zeros(len(x),int)],link_ids=link_ids,particle_start=start,particle_end=builder.particle_count,
        mounting=dict(profile='finite area bonds on CAD-derived lower envelope to fixed shell host',hard_pin=False),sensor_spec=cfg)
