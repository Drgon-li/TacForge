"""Select a simulation profile before importing the runtime."""
import os
from pathlib import Path
_here=Path(__file__).resolve().parent
__path__=([str(_here/'_fem')] if os.environ.get('TACFORGE_V4_NATIVE_PROFILE')=='fem' else [])+[str(_here)]
