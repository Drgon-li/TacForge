"""Capture the same SolverMuJoCo step without changing state import or time."""
def install_exact_step(solver):
    import warp as wp
    original=solver.step
    graphs={}
    stats={'calls':0,'graph_launches':0,'captured_graphs':0,'state_import_policy':'unchanged','physical_advances_per_call':1}
    def step(state_in,state_out,control,contacts,dt):
        if stats['calls']==0 or getattr(solver,'use_mujoco_cpu',False) or not solver.model.device.is_cuda:
            original(state_in,state_out,control,contacts,dt)
        else:
            key=(id(state_in),id(state_out))
            if key not in graphs:
                with wp.ScopedCapture(device=solver.model.device) as capture:
                    original(state_in,state_out,control,contacts,dt)
                graphs[key]=capture.graph
                stats['captured_graphs']+=1
            wp.capture_launch(graphs[key])
            stats['graph_launches']+=1
        stats['calls']+=1
    solver.step=step
    return stats
