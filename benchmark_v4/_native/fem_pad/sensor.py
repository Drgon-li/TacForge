"""Material-coordinate readout for the mounted Universa80 pad."""
import numpy as np
from benchmark_v4.data.sensor_contract import taxel_uv_m

SIZE = np.array([.028, .034, .003])

def layout():
    return taxel_uv_m()

def cell_ids(material_xy):
    return np.argmin(np.sum((np.asarray(material_xy)[:, None]-layout()[None])**2, axis=2), axis=1)
