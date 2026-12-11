"""Opt-in mixed-precision MJWarp line-search candidate, installed per process.

Contact construction, state, Hessian, friction cone and tolerance are unchanged.
Directional products/objective use FP64; derivative bisection replaces the
native approximate line minimum. Objective-decrease stopping also uses FP64.
This is not an output-force correction. Requires full-trajectory acceptance.
The equations follow the installed Apache-2.0 Newton/MJWarp solver (hash below).
"""
from pathlib import Path
import warp as wp
from mujoco_warp._src import types
from benchmark_v4.data.io import file_hash

SOURCE_SHA256='bba0c67182ade84f5375d6a066048e111edd3371b33d46a6f1246349f22bb30a'


@wp.kernel
def products(nv:int, nefc:wp.array[int], J:wp.array3d[float], M:wp.array3d[float],
             direction:wp.array2d[float], done:wp.array[bool],
             jv:wp.array2d[wp.float64], mv:wp.array2d[wp.float64]):
    w,i=wp.tid()
    if done[w]:return
    if i<nefc[w]:
        value=wp.float64(0.)
        for j in range(nv):value+=wp.float64(J[w,i,j])*wp.float64(direction[w,j])
        jv[w,i]=value
    if i<nv:
        value=wp.float64(0.)
        for j in range(nv):value+=wp.float64(M[w,i,j])*wp.float64(direction[w,j])
        mv[w,i]=value


@wp.func
def evaluate(w:int,tid:int,alpha:wp.float64,nc:int,linear:wp.float64,quadratic:wp.float64,
             x:wp.array2d[float],jv:wp.array2d[wp.float64],D:wp.array2d[float],
             kind:wp.array2d[int],ids:wp.array2d[int],friction:wp.array[types.vec5],
             dims:wp.array[int],address:wp.array2d[int],invsqrt:wp.float64):
    cost=alpha*linear+wp.float64(.5)*alpha*alpha*quadratic
    slope=linear+alpha*quadratic
    for i in range(tid,nc,wp.block_dim()):
        z=wp.float64(x[w,i])+alpha*jv[w,i]
        if kind[w,i]!=int(types.ConstraintType.CONTACT_ELLIPTIC):
            if z<wp.float64(0.):
                cost+=wp.float64(.5)*wp.float64(D[w,i])*z*z
                slope+=wp.float64(D[w,i])*z*jv[w,i]
        else:
            c=ids[w,i]
            if i==address[c,0]:
                mu=wp.float64(friction[c][0])*invsqrt
                N=mu*z
                Np=mu*jv[w,i]
                tt=wp.float64(0.);tp=wp.float64(0.)
                bottom_cost=wp.float64(.5)*wp.float64(D[w,i])*z*z
                bottom_slope=wp.float64(D[w,i])*z*jv[w,i]
                for j in range(1,dims[c]):
                    k=address[c,j]
                    y=wp.float64(x[w,k])+alpha*jv[w,k]
                    f=wp.float64(friction[c][j-1])
                    tt+=y*y*f*f
                    tp+=y*jv[w,k]*f*f
                    bottom_cost+=wp.float64(.5)*wp.float64(D[w,k])*y*y
                    bottom_slope+=wp.float64(D[w,k])*y*jv[w,k]
                T=wp.sqrt(tt)
                if N<mu*T:
                    if mu*N+T<=wp.float64(0.):
                        cost+=bottom_cost;slope+=bottom_slope
                    else:
                        dm=wp.float64(D[w,i])/(mu*mu*(wp.float64(1.)+mu*mu))
                        delta=N-mu*T
                        cost+=wp.float64(.5)*dm*delta*delta
                        slope+=dm*delta*(Np-mu*tp/T)
    return wp.vec2d(cost,slope)


@wp.kernel
def choose(nv:int,nefc:wp.array[int],direction:wp.array2d[float],Ma:wp.array2d[float],
           smooth:wp.array2d[float],x:wp.array2d[float],jv:wp.array2d[wp.float64],mv:wp.array2d[wp.float64],
           D:wp.array2d[float],kind:wp.array2d[int],ids:wp.array2d[int],friction:wp.array[types.vec5],
           dims:wp.array[int],address:wp.array2d[int],invsqrt:wp.array[float],done:wp.array[bool],
           alpha:wp.array[wp.float64],decrease:wp.array[wp.float64]):
    w,tid=wp.tid()
    if done[w]:return
    linear=wp.float64(0.);quadratic=wp.float64(0.)
    for j in range(tid,nv,wp.block_dim()):
        direction64=wp.float64(direction[w,j])
        linear+=direction64*(wp.float64(Ma[w,j])-wp.float64(smooth[w,j]))
        quadratic+=direction64*mv[w,j]
    inv=wp.float64(invsqrt[w%invsqrt.shape[0]])
    value=evaluate(w,tid,wp.float64(0.),nefc[w],linear,quadratic,x,jv,D,kind,ids,friction,dims,address,inv)
    initial=wp.tile_reduce(wp.add,wp.tile(value,preserve_type=True))[0]
    a=wp.float64(0.)
    if initial[1]<wp.float64(0.):
        high=wp.float64(1.);low=wp.float64(0.)
        for k in range(32):
            value=evaluate(w,tid,high,nefc[w],linear,quadratic,x,jv,D,kind,ids,friction,dims,address,inv)
            test=wp.tile_reduce(wp.add,wp.tile(value,preserve_type=True))[0]
            if test[1]>=wp.float64(0.):break
            high*=wp.float64(2.)
        # Convex objective, positive definite mass: bracketed derivative root.
        for k in range(48):
            a=(low+high)*wp.float64(.5)
            value=evaluate(w,tid,a,nefc[w],linear,quadratic,x,jv,D,kind,ids,friction,dims,address,inv)
            test=wp.tile_reduce(wp.add,wp.tile(value,preserve_type=True))[0]
            if test[1]<wp.float64(0.):low=a
            else:high=a
        a=(low+high)*wp.float64(.5)
    value=evaluate(w,tid,a,nefc[w],linear,quadratic,x,jv,D,kind,ids,friction,dims,address,inv)
    final=wp.tile_reduce(wp.add,wp.tile(value,preserve_type=True))[0]
    if tid==0:
        alpha[w]=a;decrease[w]=initial[0]-final[0]


@wp.kernel
def advance(nv:int,nefc:wp.array[int],direction:wp.array2d[float],jv:wp.array2d[wp.float64],
            mv:wp.array2d[wp.float64],alpha:wp.array[wp.float64],done:wp.array[bool],
            qacc:wp.array2d[float],Ma:wp.array2d[float],x:wp.array2d[float]):
    w,i=wp.tid()
    if done[w]:return
    a=alpha[w]
    if i<nv:
        qacc[w,i]=float(wp.float64(qacc[w,i])+a*wp.float64(direction[w,i]))
        Ma[w,i]=float(wp.float64(Ma[w,i])+a*mv[w,i])
    if i<nefc[w]:x[w,i]=float(wp.float64(x[w,i])+a*jv[w,i])


@wp.kernel
def finish(nv:int,tolerance:wp.array[float],meaninertia:wp.array[float],maximum:int,
           decrease:wp.array[wp.float64],gradient2:wp.array[float],iteration:wp.array[int],
           done:wp.array[bool],active:wp.array[int]):
    # One world is deliberately enforced by install(); no cross-world counter races.
    w=wp.tid()
    scale=wp.float64(meaninertia[0])*wp.float64(nv)
    tol=wp.float64(tolerance[0])
    stop=(decrease[w]/scale<tol or wp.sqrt(wp.float64(gradient2[w]))/scale<tol or iteration[w]>=maximum)
    done[w]=stop
    active[0]=int(not stop)


def install(solver):
    from mujoco_warp._src import solver as native
    m=solver.mjw_model
    if file_hash(Path(native.__file__))!=SOURCE_SHA256:
        raise RuntimeError('Unverified installed MJWarp solver')
    if (m.is_sparse or solver.mjw_data.nworld!=1 or m.opt.solver!=types.SolverType.NEWTON
            or solver.mj_model.neq or solver.mj_model.dof_frictionloss.any()):
        raise ValueError('Precision candidate requires a single dense Newton world without equality/frictionloss rows')
    original_solve,original_line=native._solve,native._linesearch
    cache={}

    def line(model,data,ctx,unused):
        if model is not m:return original_line(model,data,ctx,unused)
        scratch=cache['scratch'];jv,mv,alpha,decrease=scratch
        width=max(data.njmax,model.nv)
        wp.launch(products,(1,width),[model.nv,data.nefc,data.efc.J,data.qM,ctx.search,ctx.done,jv,mv])
        wp.launch_tiled(choose,dim=1,inputs=[model.nv,data.nefc,ctx.search,data.efc.Ma,data.qfrc_smooth,ctx.Jaref,jv,mv,
            data.efc.D,data.efc.type,data.efc.id,data.contact.friction,data.contact.dim,data.contact.efc_address,
            model.opt.impratio_invsqrt,ctx.done,alpha,decrease],block_dim=128)
        wp.launch(advance,(1,width),[model.nv,data.nefc,ctx.search,jv,mv,alpha,ctx.done,data.qacc,data.efc.Ma,ctx.Jaref])

    def iteration(model,data,ctx,costs,active):
        native._solver_iteration(model,data,ctx,costs,active)
        wp.launch(finish,1,[model.nv,model.opt.tolerance,model.stat.meaninertia,model.opt.iterations,
            cache['scratch'][3],ctx.grad_dot,data.solver_niter,ctx.done,active])

    def solve(model,data,ctx):
        if model is not m:return original_solve(model,data,ctx)
        if 'scratch' not in cache or cache['scratch'][0].shape[1]!=data.njmax:
            cache['scratch']=(wp.empty((1,data.njmax),dtype=wp.float64),wp.empty((1,model.nv),dtype=wp.float64),
                              wp.empty(1,dtype=wp.float64),wp.empty(1,dtype=wp.float64))
        cold=bool(model.opt.disableflags & types.DisableBit.WARMSTART)
        wp.copy(data.qacc,data.qacc_smooth if cold else data.qacc_warmstart)
        native.init_context(model,data,ctx,grad=True)
        wp.launch(native.solve_init_search,(1,model.nv),[ctx.Mgrad],outputs=[ctx.search,ctx.search_dot])
        costs=wp.empty((1,0),dtype=float);active=wp.full((1,),1,dtype=int)
        if model.opt.iterations:
            wp.capture_while(active,while_body=iteration,model=model,data=data,ctx=ctx,costs=costs,active=active)

    native._solve=solve;native._linesearch=line
    def restore():native._solve=original_solve;native._linesearch=original_line
    return dict(name='fp64_directional_objective_v2',status='candidate',native_source_sha256=SOURCE_SHA256,
                implementation_sha256=file_hash(Path(__file__)),native_state_dtype='float32',
                objective_dtype='float64',same_contact_model=True,
                line_minimum='convex directional derivative root; bisection',
                bracket_expansions=32,bisection_iterations=48,parallel_reduction_block_size=128,
                native_ls_tolerance_used=False,stop='unchanged objective-decrease/gradient rule evaluated with FP64 decrease'),restore
