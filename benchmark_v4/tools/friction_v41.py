"""Available single-episode friction protocols."""
from benchmark_v4.physics.friction_profiles import SPRING_PROFILE

def anchors(engine='isaac'):
    # Paired low/high normal preload tests use exactly the same shear waveform.
    if engine!='isaac':
        raise ValueError(engine)
    return [dict(id='cpu_baseline_spring_static',method='spring_balls',demo='ramp_high',cpu=True,profile=None)] + [
        dict(id='cpu_spring_'+demo,method='spring_balls',demo=demo,cpu=True,profile=SPRING_PROFILE)
        for demo in ('ramp_high','ramp_low','diagonal','yaw')] + [
        dict(id='cpu_spring_capacity30',method='spring_balls',demo='ramp_high',cpu=True,
             profile=SPRING_PROFILE,normal_load_N=30.)] + [
        dict(id='gpu_'+method+'_'+demo,method=method,demo=demo,cpu=False,
             profile=SPRING_PROFILE if method=='spring_balls' else None)
        for method in ('rigid','spring_balls') for demo in ('ramp_high','ramp_low','diagonal','yaw')]
