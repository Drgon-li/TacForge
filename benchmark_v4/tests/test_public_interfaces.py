"""Check the published method menu and asset-free access to the examples."""

from importlib import import_module

import numpy as np
import pytest

from benchmark_v4 import __version__, interaction
from benchmark_v4.deformable.__main__ import METHODS as PAD_METHODS
from benchmark_v4.registry import registry


def test_method_menu_matches_entry_points():
    menu = registry()
    assert menu["version"] == __version__.rsplit(".", 1)[0]
    interfaces = menu["interfaces"]
    pad = interfaces["benchmark_v4.deformable"]
    hand = interfaces["benchmark_v4.interaction"]
    assert set(pad["methods"]) == set(PAD_METHODS)
    assert set(hand["methods"]) == set(interaction.METHODS)
    assert set(pad["methods"].values()) | set(hand["methods"].values()) == set(menu["methods"])
    assert len(menu["methods"]) == 7
    assert hand["derived_from"] == {"object": "sdf"}
    assert pad["derived_from"] == {"elastic": "sdf"}
    for module in (pad, hand):
        for key in module["derived_from"]:
            method = menu["methods"][module["methods"][key]]
            assert method["coupling_mode"] == "observation_only"


def test_actuator_import_and_recordings_without_external_assets():
    for robot in interaction.ROBOTS:
        import_module(f"benchmark_v4.interaction.{robot}")
        ref = interaction.read(robot, "sponge", "sdf")
        sites = len(ref["global_ids"])
        assert len(np.unique(ref["global_ids"])) == sites
        for scene in interaction.OBJECTS:
            for method in interaction.METHODS:
                trial = interaction.read(robot, scene, method)
                np.testing.assert_array_equal(trial["global_ids"], ref["global_ids"])
                np.testing.assert_array_equal(trial["pad_index"], ref["pad_index"])
                assert trial["force_uvn_N"].shape == (440, sites, 3)
                assert trial["object_world_N"].shape == (440, 3)


def test_o10_missing_assets_are_reported_on_use(monkeypatch, tmp_path):
    from benchmark_v4.interaction import o10

    monkeypatch.setattr(o10, "HAND", tmp_path)
    o10.model.cache_clear()
    with pytest.raises(FileNotFoundError, match="TACTILE_ASSETS"):
        o10.geometry()
