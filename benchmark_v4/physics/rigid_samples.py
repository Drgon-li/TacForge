"""Contact sample packing and shared methods for the Newton fixture."""
from pathlib import Path
import numpy as np
from benchmark_v4.data.provenance import source_inventory


class GPU:
    def config(self):
        return dict(sensor=self.info['sensor'], runtime=self.runtime, collision_compatibility=self.compatibility, inherited_source=source_inventory(Path(self.info['frozen'])), body_labels=self.m.body_label, initial_center=self.info['initial_center'])

    def save(self, w):
        from benchmark_v4.physics.isaac import geometry
        shapes = self.info['scene'] + [p | dict(body=self.obj, role='indenter') for p in geometry(self.case)]
        w.json('scene.json', dict(body_labels=self.m.body_label, shapes=shapes, indenter_body=self.obj))

    def finish(self):
        self.wp.synchronize()
        return float(self.solver.mjw_data.time.numpy()[0])

def pack(element, pos, force, gap, fn, R, geoms, vo, vs):
    rel = vo - vs
    normal = R[0]
    vt = rel - normal * np.dot(normal, rel)
    return np.r_[element, pos, force, gap, fn, np.asarray(R).reshape(-1), geoms, vo, vs, vt]
