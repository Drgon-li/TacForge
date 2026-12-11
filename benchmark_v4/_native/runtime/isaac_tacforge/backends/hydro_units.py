"""Physical hydro stiffness in MJWarp's acceleration-normalized constraints.

The stock 1.2.1 hydro test explicitly includes effective-mass scaling. Here
normal D=h²K+hC and aref=(-K*g-(hK+C)*v)/D implement implicit Kelvin
contact F=-K*g_next-C*v_next, so the static law is F=-K*penetration and K stays in
N/m across different objects/fixtures. This changes the physical solve; it
never rescales measured forces or adds helper forces. This diagnostic compares preservation of the stock tangential velocity target
against the prior inverse scaling of that target. Exactly one integration advances time.
"""
import importlib,hashlib
import warp as wp
vec5=wp.types.vector(length=5,dtype=wp.float32)

@wp.kernel
def physical_normal_aref_implicit_v16(count:wp.array[int],tid_to_cid:wp.array[int],stiffness:wp.array[float],
                         contact_world:wp.array[int],contact_address:wp.array2d[int],contact_dim:wp.array[int],
                         constraint_D:wp.array2d[float],position:wp.array2d[float],margin:wp.array2d[float],
                         velocity:wp.array2d[float],aref:wp.array2d[float],viscous_ratio:float,dt:float,legacy_tangent:int):
    tid=wp.tid()
    if tid>=count[0]:return
    cid=tid_to_cid[tid]
    if cid<0:return
    row=contact_address[cid,0];world=contact_world[cid]
    if row<0:return
    K=stiffness[tid]
    if K>0. and constraint_D[world,row]>0.:
        penetration=position[world,row]-margin[world,row]
        C=K*viscous_ratio
        D=K*dt*dt+C*dt
        ratio=D/constraint_D[world,row]
        # MJWarp ellipse uses opt.impratio, so keep block D ratios intact.
        # Preserve its stock tangential viscous target in force units.
        for axis in range(1,contact_dim[cid]):
            tangential_row=contact_address[cid,axis]
            if tangential_row>=0:
                constraint_D[world,tangential_row]*=ratio
                if legacy_tangent == 1:
                    aref[world,tangential_row]/=ratio
                elif legacy_tangent==2:
                    # Zero next-step tangential velocity target; Coulomb cone remains active.
                    aref[world,tangential_row]=-velocity[world,tangential_row]/dt
        constraint_D[world,row]=D
        force=-K*penetration-(C+dt*K)*velocity[world,row]
        aref[world,row]=force/D

def install(solver,contacts,viscous_ratio,dt_s=.0001,tangent_law="legacy"):
    legacy_tangent={"legacy":1,"stock_velocity":0,"implicit_velocity":2}[tangent_law]
    """Process-local adapter; installed package files and other jobs untouched."""
    fwd=importlib.import_module('mujoco_warp._src.forward')
    original=fwd.forward
    source_path=fwd.__file__
    solver.hydro_unit_adapter={'physical_normal_law':'implicit F=-K*g_next-C*v_next; normal D=h^2*K+h*C; Coulomb mu preserved','viscous_ratio_s':viscous_ratio,'dt_s':dt_s,'tangent_law':tangent_law,'stock_effective_mass_scaling_removed':True,'physical_time_advances_per_step':1,'native_forward_sha256':hashlib.sha256(open(source_path,'rb').read()).hexdigest()}
    def forward(m,d):
        if m is not solver.mjw_model or d is not solver.mjw_data:return original(m,d)
        # Same ordering as installed MJWarp forward, with one normal-law
        # conversion before the ordinary constraint solve.
        energy=m.opt.enableflags & fwd.EnableBit.ENERGY
        fwd.fwd_position(m,d,factorize=False);d.sensordata.zero_();fwd.sensor.sensor_pos(m,d)
        if energy:
            if m.sensor_e_potential==0:fwd.sensor.energy_pos(m,d)
        else:d.energy.zero_()
        fwd.fwd_velocity(m,d);fwd.sensor.sensor_vel(m,d)
        if energy and m.sensor_e_kinetic==0:fwd.sensor.energy_vel(m,d)
        if not (m.opt.disableflags & fwd.DisableBit.ACTUATION):
            if m.callback.control:m.callback.control(m,d)
        fwd.fwd_actuation(m,d);fwd.fwd_acceleration(m,d,factorize=True)
        wp.launch(physical_normal_aref_implicit_v16,contacts.rigid_contact_max,[contacts.rigid_contact_count,solver._contact_tid_to_cid,contacts.rigid_contact_stiffness,d.contact.worldid,d.contact.efc_address,d.contact.dim,d.efc.D,d.efc.pos,d.efc.margin,d.efc.vel,d.efc.aref,viscous_ratio,dt_s,legacy_tangent],device=solver.model.device)
        fwd.solver.solve(m,d);fwd.sensor.sensor_acc(m,d)
    fwd.forward=forward
