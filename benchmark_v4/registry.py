"""Public Universa80 methods and their measurement semantics."""
import json
from benchmark_v4.paths import ROOT

def registry():
    return json.loads((ROOT / "configs/method_registry.json").read_text())

METHODS = registry()["methods"]
