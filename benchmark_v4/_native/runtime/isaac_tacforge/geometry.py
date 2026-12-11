"""Physical primitive/compound fixtures; concavities are never filled by a hull."""
import numpy as np

def parts(shape):
    if shape == "box": return [{"type": "box", "half": [.002, .002, .002], "position": [0., 0., 0.]}]
    if shape == "sphere": return [{"type": "sphere", "radius": .002, "position": [0., 0., 0.]}]
    if shape == "cylinder": return [{"type": "cylinder", "radius": .002, "half_height": .002, "position": [0., 0., 0.], "quat_xyzw":[.7071067811865476,0.,0.,.7071067811865476]}]
    if shape == "l_shape":
        return [{"type": "box", "half": [.003, .001, .002], "position": [0., -.002, 0.]},
                {"type": "box", "half": [.001, .002, .002], "position": [-.002, .001, 0.]}]
    if shape == "two_tips":
        return [{"type": "box", "half": [.001, .002, .001], "position": [-.002, 0., -.001]},
                {"type": "box", "half": [.001, .002, .001], "position": [.002, 0., -.001]},
                {"type": "box", "half": [.003, .002, .001], "position": [0., 0., .001]}]
    if shape == "wedge":
        # Triangular prism with an actual narrow leading edge.
        vertices = [[x,y,z] for x,z in [(-.002,.002),(.002,.002),(0.,-.002)] for y in [-.002,.002]]
        faces = [0,4,2, 1,3,5, 0,2,3,0,3,1, 2,4,5,2,5,3, 4,0,1,4,1,5]
        return [{"type": "mesh", "half":[.002,.002,.002], "vertices": vertices, "triangles": faces, "position": [0.,0.,0.]}]
    raise ValueError(shape)

def volume(part):
    if part["type"] == "box": return 8 * float(np.prod(part["half"]))
    if part["type"] == "sphere": return 4*np.pi*part["radius"]**3/3
    if part["type"] == "cylinder": return np.pi*part["radius"]**2*2*part["half_height"]
    vertices=np.asarray(part["vertices"]);faces=np.asarray(part["triangles"]).reshape(-1,3)
    return float(abs(np.einsum("ij,ij->i",vertices[faces[:,0]],np.cross(vertices[faces[:,1]],vertices[faces[:,2]])).sum()/6))

def lower_z(shape):
    p=parts(shape)
    return min(x["position"][2] - (x.get("half",[0,0,0])[2] if x["type"]=="box" else x.get("radius",x.get("half_height",.002))) for x in p)
