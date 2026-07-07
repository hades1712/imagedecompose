"""Thin wrappers around google-genai for the two call shapes we need:
structured JSON (decompose / check) and image generation (annotate / four-view).
"""
from __future__ import annotations

import json
from typing import Any

from google.genai import types

from . import mock
from .config import (
    IMAGE_MODEL,
    MOCK,
    TEXT_MODEL,
    TEXT_TEMPERATURE,
    get_genai_client,
)


def _png_part(data: bytes) -> types.Part:
    return types.Part.from_bytes(data=data, mime_type="image/png")


def generate_json(
    contents: list[Any],
    schema: type,
    model: str = TEXT_MODEL,
    temperature: float = TEXT_TEMPERATURE,
) -> dict:
    """Call a text/multimodal model and return parsed JSON matching `schema`."""
    if MOCK:
        return mock.mock_json(schema)
    resp = get_genai_client().models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=schema,
            temperature=temperature,
        ),
    )
    return json.loads(resp.text)


def generate_image(prompt: str, images: list[bytes]) -> bytes:
    """Call Nano Banana Pro with reference image(s) + prompt; return PNG bytes."""
    return generate_image_labeled([("", b) for b in images], prompt)


def generate_image_labeled(blocks: list[tuple[str, bytes]], prompt: str) -> bytes:
    """Nano Banana Pro:每张图配一句文字标签、交替排列,末尾跟总指令,返回 PNG。
    blocks = [(label, png_bytes), ...];label 为空则只放图(等价于旧的无标签调用)。
    让模型能区分各图用途(裁切图/原图整体/参考图),从而更准确地完成任务。"""
    if MOCK:
        return mock.placeholder_png(prompt)
    parts: list[types.Part] = []
    for label, data in blocks:
        if label:
            parts.append(types.Part(text=label))
        parts.append(_png_part(data))
    parts.append(types.Part(text=prompt))
    resp = get_genai_client().models.generate_content(
        model=IMAGE_MODEL,
        contents=parts,
        config=types.GenerateContentConfig(response_modalities=["IMAGE"]),
    )
    for p in resp.candidates[0].content.parts:
        if p.inline_data and p.inline_data.data:
            return p.inline_data.data
    raise RuntimeError(f"image model returned no image. text={(resp.text or '')[:200]!r}")
