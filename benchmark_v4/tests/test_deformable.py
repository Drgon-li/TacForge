"""Public examples and mechanical inputs, with no simulator or local CAD."""
import numpy as np
import pytest

from benchmark_v4.deformable import samples
from benchmark_v4.deformable.__main__ import commands, SHAPES
from benchmark_v4.deformable.geometry import body, cavity
from benchmark_v4.deformable.protocol import poses


def test_recorded_arrays():
    rows = samples.validate()
    assert len(rows) == 18
    assert all(r["operation_ok"] and r["balance_ok"] for r in rows.values())
    assert sum(r["stable_readout"] for r in rows.values()) == 8
    for row in rows.values():
        if "off_table" in row:
            assert row["off_table"]["lost"] == 0


@pytest.mark.parametrize("scene", SHAPES)
def test_shared_trajectory_and_geometry(scene, tmp_path):
    plan = list(commands(scene, "all", tmp_path))
    assert [step[0] for step in plan] == ["simulate"] * 5 + ["backing", "audit"]
    assert plan[5][1] == plan[2][3]
    assert len(plan[-1]) == 7
    assert not list(tmp_path.iterdir())
    single = scene == "press"
    q, tet, fixed = body(SHAPES[scene], single)
    assert bool(fixed.any()) == single
    if scene == "duck":
        assert cavity(q, tet)[1] > 0
    assert np.min(np.linalg.det(q[tet[:, 1:]] - q[tet[:, :1]])) > 0
    for _, shape, method, _, *args in plan[:5]:
        assert shape == SHAPES[scene]
        assert ("--bench" in args) == single
        if scene == "duck":
            assert "--sealed" in args
            assert float(args[args.index("--restore") + 1]) == (34 if method == "spring" else 26.5)


def test_lift_excursion():
    positions, frames = poses("foam", False, np.array([0.0, 0.9, 1.4, 2.2]))
    np.testing.assert_allclose(positions[1, :, 2] - positions[0, :, 2], 0.034)
    np.testing.assert_allclose(positions[2, :, 0] - positions[1, :, 0], 0.028)
    np.testing.assert_allclose(np.linalg.det(frames), 1.0)
