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
    with_thoughts: bool = False,
) -> dict | tuple[dict, list[str]]:
    """Call a text/multimodal model and return parsed JSON matching `schema`.

    with_thoughts=True:请求侧开 include_thoughts,让模型返回思考;返回 (data, thoughts)。
    thoughts 是模型自己产出的 thought part 文本(节点可作为 thought 事件发给 GE 展示)。
    注:thought_signature 用于【把带思考的模型回合重新发回模型】的多轮场景;我们每次调用都是
    独立一发(不回传历史模型回合),所以无需保存/回传 signature。"""
    if MOCK:
        data = mock.mock_json(schema)
        return (data, []) if with_thoughts else data
    cfg: dict[str, Any] = dict(
        response_mime_type="application/json",
        response_schema=schema,
        temperature=temperature,
    )
    if with_thoughts:
        # 实测:结构化 JSON 输出下,只开 include_thoughts 不回思考;需同时给 thinking_budget=-1(自动)。
        cfg["thinking_config"] = types.ThinkingConfig(
            include_thoughts=True, thinking_budget=-1)
    resp = get_genai_client().models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(**cfg),
    )
    if not with_thoughts:
        return json.loads(resp.text)
    thoughts: list[str] = []
    json_text: list[str] = []
    for p in resp.candidates[0].content.parts:
        if getattr(p, "thought", None) and p.text:
            thoughts.append(p.text)          # 模型思考(thought=True 的 part)
        elif p.text:
            json_text.append(p.text)         # 正式 JSON 输出
    return json.loads("".join(json_text) or resp.text), thoughts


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
