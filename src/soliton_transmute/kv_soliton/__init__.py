"""Solitonic KV-Cache Research & Falsification Package.

Modules:
- gdn_resonance: System #4 Cross-Fiber Resonance Score (WY chunk extraction + symmetric triangular norm).
- darboux_condenser: System #3 Bounded W_local + B_sol + rescaled FP32 M_rad + 2nd-order cumulant LSE fusion.
- elastic_merge: System #5 Pre-RoPE Complex-Phase Elastic Merging with mandatory quadruple guard + FP64 phase.
- page_e8_svd: System #7 Frozen-GQA 2D Page Compression (7A Hadamard+E8P 2.25 bpw, 7B SVD r=4 + E8P 2.88 bpw).
"""

from . import darboux_condenser, elastic_merge, gdn_resonance, page_e8_svd

__all__ = [
    "gdn_resonance",
    "darboux_condenser",
    "elastic_merge",
    "page_e8_svd",
]
