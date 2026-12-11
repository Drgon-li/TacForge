"""V3 SI constants and canonical JSON for stable physical identities."""
import json
from typing import Any
SENSOR_FOOTPRINT_M = (0.0273, 0.0192)
SENSOR_THICKNESS_M = 0.0015

def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
