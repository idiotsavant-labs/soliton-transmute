#!/usr/bin/env python3
"""Kept for old commands and imports: the code is `soliton_transmute.perfiles.p27b_11gb` (use scripts/transmutar.py --perfil 27b-11gb)."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from soliton_transmute.perfiles import p27b_11gb as _mod  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(_mod.main())
sys.modules[__name__] = _mod
