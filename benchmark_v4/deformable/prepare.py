"""Build pad contact tables locally from the registered silicone mesh."""

from .geometry import cad, columns, ROOT
from .pad_asset import build

if __name__ == "__main__":
    cad()
    columns()
    build()
    print("Pad tables:", ROOT)
