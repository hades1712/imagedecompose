"""Standalone runner (no `adk web` needed).

Usage:
    python run_local.py main.png [ref1.png ref2.png ...]

第一个之后的图片会作为参考/标注图一并传入;由 classify 节点判定各自角色
(Phase A 为 AUTO_CONFIRM 自动采纳)。
"""
from __future__ import annotations

import asyncio
import json
import mimetypes
import sys
from pathlib import Path

from dotenv import load_dotenv

# Load .env BEFORE importing the package (config.py reads env at import time).
load_dotenv(Path(__file__).parent / ".env")

import os  # noqa: E402

from google.adk.runners import Runner  # noqa: E402
from google.adk.sessions import InMemorySessionService  # noqa: E402
from google.adk.artifacts import GcsArtifactService, InMemoryArtifactService  # noqa: E402
from google.genai import types  # noqa: E402

from decompose_agent import root_agent  # noqa: E402

APP = "decompose_agent"   # 与 App.name / 加载目录名一致(artifact/session 前缀)


def _artifact_service():
    """有 GCS_BUCKET 且非 MOCK -> 存到 GCS;否则内存(离线)。"""
    bucket = os.getenv("GCS_BUCKET")
    if bucket and os.getenv("MOCK", "0").lower() not in ("1", "true", "yes"):
        print(f"[artifacts] GcsArtifactService bucket=gs://{bucket}", file=sys.stderr)
        return GcsArtifactService(bucket_name=bucket)
    print("[artifacts] InMemoryArtifactService (离线)", file=sys.stderr)
    return InMemoryArtifactService()


async def main(image_paths: list[str]) -> None:
    img_parts = []
    for path in image_paths:
        data = open(path, "rb").read()
        mime = mimetypes.guess_type(path)[0] or "image/png"
        img_parts.append(types.Part.from_bytes(data=data, mime_type=mime))

    runner = Runner(
        agent=root_agent,
        app_name=APP,
        session_service=InMemorySessionService(),
        artifact_service=_artifact_service(),
    )
    session = await runner.session_service.create_session(
        app_name=APP, user_id="local"
    )
    msg = types.Content(
        role="user",
        parts=[types.Part(text="拆解并细化这张概念图")] + img_parts,
    )

    final = None
    async for event in runner.run_async(
        user_id="local", session_id=session.id, new_message=msg
    ):
        if getattr(event, "output", None) is not None:
            final = event.output

    print(json.dumps(final, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python run_local.py <main_image> [ref1 ref2 ...]")
    asyncio.run(main(sys.argv[1:]))
