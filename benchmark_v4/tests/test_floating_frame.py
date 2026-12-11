"""CPU arithmetic checks for the opt-in frame; not solver acceptance."""
import importlib.util
import unittest
from types import SimpleNamespace

import numpy as np


@unittest.skipUnless(importlib.util.find_spec('warp'), 'Warp runtime required')
class FloatingFrameTests(unittest.TestCase):
    def test_roundtrip_reference_and_twists(self):
        import warp as wp
        from scipy.spatial.transform import Rotation
        from benchmark_v4.physics.floating_frame import FloatingFrame
        wp.init()
        with wp.ScopedDevice('cpu'):
            q=Rotation.from_euler('z',.34).as_quat()
            poses=np.array([[.01,-.02,.03,*q],[0,0,0,0,0,0,1]],np.float32)
            x=np.array([[.001,.002,-.001],[-.003,.004,0]],np.float32)
            v=np.array([[.01,.02,0],[-.01,0,0]],np.float32)
            twist=np.array([[.02,.03,.04,0,0,2.],[0,0,0,0,0,0]],np.float32)
            def a(value,dtype):return wp.array(value,dtype=dtype,device='cpu')
            model=SimpleNamespace(device='cpu',gravity=a([[0,0,0]],wp.vec3),body_q=a(poses,wp.transform),
                particle_q=a(x,wp.vec3),shape_transform=a(poses,wp.transform),shape_body=a([-1,1],int),
                joint_X_p=a(poses,wp.transform),joint_parent=a([-1,0],int))
            def state():return SimpleNamespace(body_q=a(poses,wp.transform),particle_q=a(x,wp.vec3),
                particle_qd=a(v,wp.vec3),body_qd=a(twist,wp.spatial_vector))
            s0,s1=state(),state()
            solver=SimpleNamespace(body_q_prev=a(poses,wp.transform),body_inertia_q=a(poses,wp.transform),
                particle_q_prev=a(x,wp.vec3),inertia=a(x,wp.vec3),rigid_contact_history=False)
            frame=FloatingFrame(model,solver,s0,s1,0)
            frame.begin()
            np.testing.assert_allclose(s0.body_q.numpy()[0],[0,0,0,0,0,0,1],atol=1e-14)
            rotated=Rotation.from_quat(q).inv().apply(v)
            np.testing.assert_allclose(s0.particle_qd.numpy(),rotated,atol=2e-9)
            # Body-attached shape transforms stay local; only world shapes change.
            np.testing.assert_array_equal(model.shape_transform.numpy()[1],poses[1])
            frame.end()
            np.testing.assert_allclose(s0.particle_q.numpy(),x,atol=2e-9)
            np.testing.assert_allclose(s0.body_q.numpy(),poses,atol=3e-8)
            np.testing.assert_allclose(s0.body_qd.numpy(),twist,atol=4e-9)
            np.testing.assert_allclose(s0.particle_qd.numpy(),v,atol=3e-9)
            for value,expected in [(model.body_q,poses),(model.particle_q,x),
                                   (model.shape_transform,poses),(model.joint_X_p,poses)]:
                np.testing.assert_array_equal(value.numpy(),expected)


if __name__=='__main__':unittest.main()
