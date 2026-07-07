"""Mock backends for offline / zero-cost end-to-end runs.

Enabled with env `MOCK=1`. Replaces:
  * Gemini structured JSON  -> canned parts / critique
  * Nano Banana Pro images  -> deterministic solid-color PNGs (stdlib only)

Artifacts (annotated image / four-views / parts.json) are persisted by the
Runner's ArtifactService; in MOCK runs use InMemoryArtifactService (offline).

To exercise the annotate<->critic loop more than once, set MOCK_FAIL_ITERS=N:
the mock `critic` reports `complete=False` for the first N calls, then True.
(annotate itself is now real PIL drawing — only the LLM calls are mocked.)
"""
from __future__ import annotations

import hashlib
import os
import struct
import zlib

from .schemas import Critique, ImageRoles, Intent, MissingPart, Parts

# One canonical parts list (with bbox + symmetric), reused by mock decompose so
# the PIL annotation and four-view fan-out stay consistent.
CANON_PARTS = [
    {"id": "P1", "name": "头部", "description": "圆润卡通造型，哑光塑料质感",
     "symmetric": False, "boxes": [[40, 380, 250, 620]]},
    {"id": "P2", "name": "躯干", "description": "盔甲分块，金属高光",
     "symmetric": False, "boxes": [[250, 200, 600, 760]]},
    {"id": "P3", "name": "护腿", "description": "左右对称，褐金分段板甲",
     "symmetric": True, "boxes": [[600, 280, 920, 460], [600, 540, 920, 720]]},
]

_critic_calls = 0  # process-local counter (fine for single-process InMemoryRunner)


def mock_json(schema: type) -> dict:
    global _critic_calls
    if schema is Parts:
        return {"parts": [dict(p) for p in CANON_PARTS]}
    if schema is Critique:
        fail_iters = int(os.getenv("MOCK_FAIL_ITERS", "0"))
        _critic_calls += 1
        complete = _critic_calls > fail_iters
        # 未通过时模拟一次“名称修正”,演示循环;通过时两列表为空
        return {
            "complete": complete,
            "name_fixes": [] if complete else [
                {"id": "P1", "correct_name": "头部(已修正)", "reason": "mock 演示改名"}
            ],
            "missing": [],
        }
    if schema is ImageRoles:
        # mock: 第0张主图,其余全局参考
        return {"images": [{"index": 0, "role": "main", "part_hint": "", "reason": "mock"}]}
    if schema is MissingPart:
        return {"name": "用户标注件", "description": "mock", "symmetric": False,
                "boxes": [[100, 100, 300, 300]]}
    if schema is Intent:
        # mock: 用环境变量模拟用户意图,默认“确认前进”
        op = os.getenv("MOCK_INTENT", "advance")
        if op == "advance":
            return {"summary": "确认,继续", "advance": True, "actions": [],
                    "needs_clarification": False, "clarification": ""}
        if op == "rename":
            return {"summary": "把 P1 改名", "advance": False,
                    "actions": [{"op": "rename", "targets": ["P1"], "name": "改名件"}],
                    "needs_clarification": False, "clarification": ""}
        return {"summary": "mock", "advance": True, "actions": [],
                "needs_clarification": False, "clarification": ""}
    raise ValueError(f"mock_json: unhandled schema {schema!r}")


def placeholder_png(seed: str, size: int = 256) -> bytes:
    """Deterministic solid-color PNG; color derived from `seed` so different
    prompts produce visibly different files."""
    d = hashlib.md5(seed.encode("utf-8")).digest()
    rgb = (d[0], d[1], d[2])

    def _chunk(typ: bytes, data: bytes) -> bytes:
        body = typ + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)  # 8-bit RGB
    row = b"\x00" + bytes(rgb) * size                          # filter byte + pixels
    raw = row * size
    idat = zlib.compress(raw)
    return sig + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")
