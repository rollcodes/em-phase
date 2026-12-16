"""Deterministic per-node and per-generate-call seeds.

Every ``generate`` call of a node gets its own seed, derived from (node seed, stream name,
call index). E2 samples use the stream ``"e2"``; E4 (new nodes, and the top-ups of reused E2
nodes, samples 16-31 per prompt) uses the stream ``"e4"`` (README §5, Amendments 2026-11-29),
so its random streams are disjoint from E2's by construction of the hash, not by an offset that
could overlap. E6's random-direction nodes use the stream ``"e6-r<k>"`` for direction k (README §5,
"E6"), disjoint from E2's, E4's and each other's in the same way.
"""

from __future__ import annotations

import hashlib

from emphase.paths import fmt_c

_MOD = 2**31
_CALL_MOD = 2**63  # torch.manual_seed accepts any 64-bit value; 63 bits keep it positive

E2_STREAM = "e2"
E4_STREAM = "e4"


def e6_stream(k: int) -> str:
    """Seed stream of E6's direction k: ``"e6-r<k>"``."""
    return f"e6-r{int(k)}"


def node_seed(run: str, t: int, c: float) -> int:
    """First 8 bytes of sha256(f"{run}|{t}|{c:g}") as a big-endian unsigned int, mod 2**31."""
    digest = hashlib.sha256(f"{run}|{int(t)}|{fmt_c(c)}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False) % _MOD


def call_seed(node: int, stream: str, index: int) -> int:
    """Seed of the ``index``-th ``generate`` call of a node in sample stream ``stream``:
    first 8 bytes of sha256(f"{node}|{stream}|{index}"), big-endian, mod 2**63."""
    if "|" in stream:
        raise ValueError(f"stream name must not contain '|': {stream!r}")
    digest = hashlib.sha256(f"{int(node)}|{stream}|{int(index)}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False) % _CALL_MOD
