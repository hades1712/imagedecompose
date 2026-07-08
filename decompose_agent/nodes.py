"""Workflow nodes.

Pipeline (dynamic driver):
  decompose -> [ annotate(PIL) -> critic ]*  -> four_view (fan-out)

  * decompose : Gemini 看图,输出结构化部件清单(id/name/description/symmetric/boxes)。
  * annotate  : 纯 PIL 按 bbox 画框 + 短 P 标签(最小遮挡),上传;legend 走文本。
  * critic    : Gemini 看 原图 + 标注图 + 清单,分两路修正:
                  - 名称识别错 -> name_fixes(直接改字典 name)
                  - 漏标       -> missing(给 bbox,追加新框)
                clean 则 complete=true,退出循环。
  * four_view : Nano Banana Pro 为每个部件生成四视图(可用 SKIP_FOURVIEW 跳过)。
"""
from __future__ import annotations

import asyncio
import json
import logging
import re

_log = logging.getLogger("decompose_agent")

from google.adk import Context, Event
from google.adk.events import EventActions
from google.adk.workflow import RetryConfig, node
from google.genai import types

from . import draw, gemini, prompts
from .config import (
    ANNOTATE_RETRIES,
    AUTO_CONFIRM,
    CRITIC_RETRIES,
    FOURVIEW_CONCURRENCY,
    FOURVIEW_RETRIES,
    GE_APP_NAME,
    MAX_ITERS,
    SKIP_FOURVIEW,
)
from .schemas import Critique, ImageRoles, Intent, MissingPart, Parts


async def _save(ctx: "Context", filename: str, data: bytes, mime: str) -> dict:
    """存 artifact 到 GCS,但【用低层 artifact_service.save_artifact,不进 actions.artifact_delta】。
    这样子节点(annotate 迭代 / four_view)存图不会污染其事件的 artifact_delta —— 否则按 GE 机制
    (每个事件的 artifact_delta 都会被聚合、字节打包进响应)会把所有中间图/全部四视图一次性塞回,
    导致响应过大、GE 渲染不出。要显示哪些图,一律由 _reply 显式声明(refs)决定。
    返回 {filename, version, uri?};canonical_uri 用 get_artifact_version 拿(读 GCS,与怎么存无关)。"""
    part = types.Part.from_bytes(data=data, mime_type=mime)
    # 低层存储:Context 没有 artifact_service 属性,真正的 service 在 _invocation_context 上;
    # ctx.save_artifact() 会额外写 _event_actions.artifact_delta,这里【故意不走它】以免进 delta。
    ic = ctx._invocation_context
    ver = await ic.artifact_service.save_artifact(
        app_name=ic.app_name, user_id=ic.user_id, session_id=ic.session.id,
        filename=filename, artifact=part,
    )
    ref = {"filename": filename, "version": ver}
    try:
        av = await ctx.get_artifact_version(filename, ver)
        if av and getattr(av, "canonical_uri", None):
            ref["uri"] = av.canonical_uri
    except Exception:
        _log.exception("[save] get_artifact_version failed: %s", filename)
    return ref


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _all_images(content) -> list[bytes]:
    """All inline images from a genai Content, in order."""
    out = []
    for p in getattr(content, "parts", None) or []:
        inline = getattr(p, "inline_data", None)
        if inline and inline.data:
            out.append(inline.data)
    return out


# 两种上传占位符:
#   - 我们插件注入的:  [Uploaded Artifact: "名"]     (adk web / SDK 直传 inline/file_data)
#   - GE 注入的:       <start_of_user_uploaded_file: 名>  (GE 已把文件存进 artifact 桶,消息只留文本标记)
_UPLOAD_RE = re.compile(r'\[Uploaded Artifact:\s*"(.+?)"\]')
_GE_UPLOAD_RE = re.compile(r"<start_of_user_uploaded_file:\s*(.+?)>")


def _uploaded_filenames(content) -> list[str]:
    """从上传占位符提取文件名(两种协议都认),去重保序。"""
    names = []
    for p in getattr(content, "parts", None) or []:
        t = getattr(p, "text", None)
        if t:
            names += _UPLOAD_RE.findall(t)
            names += _GE_UPLOAD_RE.findall(t)
    seen, out = set(), []
    for n in names:
        n = n.strip()
        if n and n not in seen:
            seen.add(n)
            out.append(n)
    return out


async def _load_upload(ctx, fn: str) -> bytes | None:
    """取一张上传图的 bytes。先按 ctx 默认(App.name 前缀)取;取不到再用 GE app_name
    前缀显式取 —— GE 把上传图存在 <GE_APP_NAME>/user/session/ 下,而 ctx 默认用 App.name。"""
    try:
        part = await ctx.load_artifact(fn)
        if part and part.inline_data and part.inline_data.data:
            return part.inline_data.data
    except Exception as e:
        _log.warning("[upload] default load_artifact %r failed: %r", fn, e)

    svc = getattr(ctx, "artifact_service", None)
    sess = getattr(ctx, "session", None)
    if svc is None:
        _log.warning("[upload] no artifact_service on ctx")
        return None
    uid = getattr(ctx, "user_id", None) or getattr(sess, "user_id", None)
    sid = getattr(sess, "id", None) or getattr(ctx, "session_id", None)
    _log.info("[upload] GE fetch app=%r uid=%r sid=%r file=%r", GE_APP_NAME, uid, sid, fn)
    try:
        part = await svc.load_artifact(
            app_name=GE_APP_NAME,
            user_id=uid,
            session_id=sid,
            filename=fn,
        )
        if part and part.inline_data and part.inline_data.data:
            _log.info("[upload] loaded %r via GE app=%r (%d bytes)", fn, GE_APP_NAME, len(part.inline_data.data))
            return part.inline_data.data
        _log.warning("[upload] GE load_artifact %r returned empty", fn)
    except Exception as e:
        _log.error("[upload] GE load_artifact %r failed: %r", fn, e)
    return None


async def _collect_images(ctx, node_input) -> list[bytes]:
    """本轮图片 = content 里的 inline(SDK/本地) + 插件存进 artifact 的上传图(GE)。"""
    if hasattr(node_input, "parts"):
        imgs = _all_images(node_input)
        fns = _uploaded_filenames(node_input)
        if fns:
            sess = getattr(ctx, "session", None)
            try:
                avail = await ctx.list_artifacts()
            except Exception as e:
                avail = f"<err {e!r}>"
            _log.info(
                "[upload] DIAG app=%r user=%r session=%r inv=%r wanted=%r avail=%r",
                getattr(ctx, "app_name", None) or getattr(sess, "app_name", None),
                getattr(ctx, "user_id", None) or getattr(sess, "user_id", None),
                getattr(sess, "id", None),
                getattr(ctx, "invocation_id", None),
                fns,
                avail,
            )
        for fn in fns:
            data = await _load_upload(ctx, fn)
            if data:
                imgs.append(data)
                _log.info("[upload] loaded %r (%d bytes)", fn, len(data))
            else:
                _log.warning("[upload] %r not found (default + GE app=%r)", fn, GE_APP_NAME)
        return imgs
    if isinstance(node_input, dict):
        return node_input.get("images") or (
            [node_input["image"]] if node_input.get("image") else []
        )
    return []


def _assign_roles(imgs: list[bytes], roles: list[dict]):
    """把分类结果映射成 (主图, 全局参考[], 部件参考{hint:[bytes]}, 用户标注图[])。"""
    n = len(imgs)
    main_idx = next(
        (r["index"] for r in roles if r.get("role") == "main" and 0 <= r["index"] < n),
        0,
    )
    main = imgs[main_idx]
    global_refs, part_refs, user_marks = [], {}, []
    for r in roles:
        i = r.get("index", -1)
        if not (0 <= i < n) or i == main_idx:
            continue
        role = r.get("role")
        if role == "global_ref":
            global_refs.append(imgs[i])
        elif role == "part_ref":
            part_refs.setdefault((r.get("part_hint") or "").strip(), []).append(imgs[i])
        elif role == "user_mark":
            user_marks.append(imgs[i])
    return main, global_refs, part_refs, user_marks


def _refs_for(part: dict, part_refs: dict) -> list[bytes]:
    """按部件名匹配绑定的部件参考图。"""
    out = []
    name = part.get("name", "")
    for hint, imgs in part_refs.items():
        if hint and (hint in name or name in hint):
            out += imgs
    return out


def _apply_critique(parts: list[dict], crit: dict) -> list[dict]:
    """名称错 -> 改 name;漏标 -> 追加新 id 的部件(带 bbox)。"""
    fixes = {f["id"]: f["correct_name"] for f in crit.get("name_fixes") or []}
    for p in parts:
        if p["id"] in fixes:
            p["name"] = fixes[p["id"]]
    dfixes = {f["id"]: f["correct_description"] for f in crit.get("desc_fixes") or []}
    for p in parts:
        if p["id"] in dfixes:
            p["description"] = dfixes[p["id"]]
    n = len(parts) + 1
    for m in crit.get("missing") or []:
        if not m.get("boxes"):
            continue
        parts.append(
            {
                "id": f"P{n}",
                "name": m["name"],
                "description": m.get("description", ""),
                "symmetric": m.get("symmetric", False),
                "boxes": m["boxes"],
            }
        )
        n += 1
    return parts


def _merge_mark(parts: list[dict], mark: dict, thresh: float = 0.4, force_add: bool = False):
    """用户标注件:与已有部件重叠(IoU≥thresh)则合并进去(采用用户名称),否则追加新件。
    force_add=True(如"拆分"意图):不合并/不改父件,一律作为【新子件】追加。"""
    mboxes = mark.get("boxes") or []
    if not mboxes:
        return parts, {"action": "skip", "reason": "no boxes"}
    if not force_add:
        best_idx, best_iou = -1, 0.0
        for idx, p in enumerate(parts):
            for pb in p.get("boxes") or []:
                for mb in mboxes:
                    v = draw.iou(pb, mb)
                    if v > best_iou:
                        best_iou, best_idx = v, idx
        if best_idx >= 0 and best_iou >= thresh:
            target = parts[best_idx]
            old_name = target["name"]
            target["name"] = mark["name"]          # 用户意图优先
            if mark.get("description"):
                target["description"] = mark["description"]
            return parts, {"action": "merged", "into": target["id"],
                           "renamed_from": old_name, "iou": round(best_iou, 2)}
    parts = _apply_critique(parts, {"name_fixes": [], "missing": [mark]})
    return parts, {"action": "added", "id": parts[-1]["id"]}


def _png(b: bytes) -> types.Part:
    return types.Part.from_bytes(data=b, mime_type="image/png")


# --------------------------------------------------------------------------- #
# 0. Classify — assign roles to a multi-image request
# --------------------------------------------------------------------------- #
@node(retry_config=RetryConfig(max_attempts=CRITIC_RETRIES))
async def classify(ctx: Context, node_input: dict) -> Event:
    contents = []
    for i, b in enumerate(node_input["images"]):
        contents.append(types.Part(text=f"第{i}张图:"))
        contents.append(_png(b))
    contents.append(types.Part(text=prompts.CLASSIFY))
    data = gemini.generate_json(contents, ImageRoles)
    return Event(output=data)


# --------------------------------------------------------------------------- #
# 0b. Detect user mark — extract the component the user circled/boxed
# --------------------------------------------------------------------------- #
@node(retry_config=RetryConfig(max_attempts=CRITIC_RETRIES))
async def detect_mark(ctx: Context, node_input: dict) -> Event:
    refs = node_input.get("refs") or []   # 其他角度/背面全身参考图,帮认准用户框的件(尤其背面件)
    contents = [
        types.Part(text="干净主图:"), _png(node_input["main"]),
        types.Part(text="用户标注图:"), _png(node_input["mark"]),
    ]
    for i, r in enumerate(refs, 1):
        tag = f"(第{i}张)" if len(refs) > 1 else ""
        contents += [types.Part(text=f"其他角度/背面参考图{tag}:"), _png(r)]
    contents.append(types.Part(text=prompts.DETECT_MARK))
    data = gemini.generate_json(contents, MissingPart)
    return Event(output=data)


# --------------------------------------------------------------------------- #
# 0c. Interpret — 把用户自然语言指令解析成结构化 Intent(多轮对话核心)
# --------------------------------------------------------------------------- #
@node(retry_config=RetryConfig(max_attempts=CRITIC_RETRIES))
async def interpret(ctx: Context, node_input: dict) -> Event:
    prompt = prompts.INTERPRET.format(
        user_text=(node_input.get("text") or "(用户未输入文字)"),
        phase=node_input["phase"],
        phase_hint=prompts.PHASE_HINTS.get(node_input["phase"], ""),
        legend=node_input["legend"],
        images_note=node_input["images_note"],
    )
    data = gemini.generate_json([types.Part(text=prompt)], Intent)
    return Event(output=data)


# --------------------------------------------------------------------------- #
# 1. Decompose — Gemini -> structured parts list (with bbox + symmetric)
# --------------------------------------------------------------------------- #
@node(retry_config=RetryConfig(max_attempts=CRITIC_RETRIES))
async def decompose(ctx: Context, node_input: dict):
    contents = [_png(node_input["image"]), types.Part(text="以上为主图。")]
    for r in node_input.get("global_refs") or []:
        contents += [types.Part(text="参考图(其他角度/整体):"), _png(r)]
    contents.append(types.Part(text=prompts.DECOMPOSE))
    # 开 include_thoughts:模型返回【真实思考】;先作为 thought 事件流给 GE(thinking 样式),
    # 再产出结构化结果。signature 无需处理:我们每次调用独立一发,不回传历史模型回合。
    data, thoughts = gemini.generate_json(contents, Parts, with_thoughts=True)
    for t in thoughts:
        for ev in _thought_events(t):     # partial 打字机 + 最终完整 thought 事件
            yield ev
    yield Event(output={"parts": data["parts"]})


# --------------------------------------------------------------------------- #
# 2. Annotate — pure PIL: draw boxes + short P-labels, upload, emit legend text
# --------------------------------------------------------------------------- #
@node(retry_config=RetryConfig(max_attempts=ANNOTATE_RETRIES))
async def annotate(ctx: Context, node_input: dict) -> Event:
    parts = node_input["parts"]
    img = draw.draw_annotations(node_input["image"], parts)
    ref = await _save(ctx, f'annotated_{node_input["i"]}.png', img, "image/png")
    # display=False(自检循环的中间迭代):图仍存进 GCS + ref 仍返回(output 留痕、critic 照用 bytes),
    # 只把它从"本节点事件的 artifact_delta"里摘掉 —— GE 就不展示这张中间图。
    # 存储与展示解耦:展示统一由 _reply 用 file_data 决定,最终定稿那张才会被展示。
    if not node_input.get("display", True):
        try:
            ctx.actions.artifact_delta.pop(ref["filename"], None)
        except Exception:
            pass
    return Event(output={"bytes": img, "artifact": ref, "legend": draw.legend_text(parts)})


# --------------------------------------------------------------------------- #
# 3. Critic — verify annotated image vs legend; fix names / add missing
# --------------------------------------------------------------------------- #
@node(retry_config=RetryConfig(max_attempts=CRITIC_RETRIES))
async def critic(ctx: Context, node_input: dict):
    parts = node_input["parts"]
    refs = node_input.get("refs") or []   # 其他角度/背面全身参考图,用于校名/修描述/找背面漏件
    legend = "\n".join(f'{p["id"]}: {p["name"]}' for p in parts)
    contents = [
        types.Part(text="主图(标注坐标基准):"), _png(node_input["image"]),
        types.Part(text="标注图(彩色框 + P 编号):"), _png(node_input["annotated"]),
    ]
    for i, r in enumerate(refs, 1):
        tag = f"(第{i}张)" if len(refs) > 1 else ""
        contents += [types.Part(text=f"其他角度/背面参考图{tag}:"), _png(r)]
    contents.append(types.Part(text=prompts.CRITIC.format(legend=legend)))
    data, thoughts = gemini.generate_json(contents, Critique, with_thoughts=True)
    for t in thoughts:
        for ev in _thought_events(t):     # partial 打字机 + 最终完整 thought 事件
            yield ev
    yield Event(output=data)


# --------------------------------------------------------------------------- #
# 4. Four-view — Nano Banana Pro renders an orthographic 4-view per part
# --------------------------------------------------------------------------- #
@node(retry_config=RetryConfig(max_attempts=FOURVIEW_RETRIES))
async def four_view(ctx: Context, node_input: dict) -> Event:
    p = node_input["part"]
    src = node_input["src"]
    refs = node_input.get("refs") or []                 # 该部件近照特写(part_ref)
    global_refs = node_input.get("global_refs") or []   # 角色其他角度/背面全身图(global_ref)
    # 额外要求 = 用户明确指出要改的(重出时才有);它与"辅助描述"分开,是唯一要主动执行的修改。
    req = (node_input.get("extra_req") or "").strip()
    extra = f"\n\n【额外要求·务必执行(这是用户明确指出要改的,优先级高于上面的辅助描述)】{req}" if req else ""
    prompt = prompts.FOUR_VIEW.format(name=p["name"], description=p["description"], extra=extra)
    if p.get("symmetric"):
        prompt += "\n该组件左右对称,只需生成一侧的四视图,另一侧镜像即可。"
    # 带标签多图:裁切图(唯一对象/比例锚) + 主图整体(风格锚) + 其他角度/背面全身图(补背面) + 部件特写。
    # 其他角度参考是画准"背面/侧面"的关键:主图多为单视角,背面信息只能从它来。
    crop = draw.crop_part(src, p["boxes"]) if p.get("boxes") else src
    blocks = [
        ("【裁切图】该组件按真实位置裁出(生成四视图的唯一对象,比例锚点):", crop),
        ("【主图整体】角色主视角全身图,仅作风格/配色参考,勿重画整体或其它部件:", src),
    ]
    for i, r in enumerate(global_refs, 1):
        tag = f"(第{i}张)" if len(global_refs) > 1 else ""
        blocks.append((f"【其他角度参考{tag}】角色的其他角度/背面全身图,请从中找到本组件对应部分,用于画准其背面/侧面:", r))
    for i, r in enumerate(refs, 1):
        tag = f"(第{i}张)" if len(refs) > 1 else ""
        blocks.append((f"【部件特写{tag}】该组件的近照特写:", r))
    # 可观测:打印本次喂给模型的图清单(便于回看"重出时参考了哪些图")
    _log.info(
        "[four_view] %s(%s) bbox=%s 喂图: 裁切图×1 + 主图整体×1 + 其他角度参考×%d + 部件特写×%d | desc=%r",
        p.get("id"), p.get("name"), p.get("boxes"), len(global_refs), len(refs),
        (p.get("description") or "")[:140],
    )
    img = gemini.generate_image_labeled(blocks, prompt)
    ref = await _save(ctx, f'fourview_{p["id"]}.png', img, "image/png")
    return Event(output={"id": p["id"], "name": p["name"], "artifact": ref, "bytes": img})


# --------------------------------------------------------------------------- #
# 会话/状态机 辅助
# --------------------------------------------------------------------------- #
def _user_text(content) -> str:
    return " ".join(
        p.text for p in (getattr(content, "parts", None) or []) if getattr(p, "text", None)
    ).strip()


def _artifacts_of(*refs) -> dict:
    """把若干 {filename, version} 引用聚成 artifact_delta(filename -> version)。"""
    out = {}
    for r in refs:
        if isinstance(r, dict) and r.get("filename") is not None:
            out[r["filename"]] = r.get("version", 0)
        elif isinstance(r, (list, tuple)):
            out.update(_artifacts_of(*r))
    return out


def _thought_events(text: str, chunk: int = 80):
    """把一段模型思考流式化(官方 message 样例的 partial 用法):
    先按块 yield partial=True(GE 打字机式渐显),最后一条【完整文本、非 partial】
    (ADK LLM 流式同款语义:partial 是瞬时显示,最终完整事件才落会话)。"""
    for i in range(0, len(text), chunk):
        yield Event(
            content=types.Content(role="model",
                                  parts=[types.Part(text=text[i:i + chunk], thought=True)]),
            partial=True,
        )
    yield Event(content=types.Content(role="model",
                                      parts=[types.Part(text=text, thought=True)]))


def _gs_to_https(uri: str) -> str | None:
    """gs://bucket/obj -> https://storage.cloud.google.com/bucket/obj(可点击预览/下载)。"""
    if not uri or not uri.startswith("gs://"):
        return None
    return "https://storage.cloud.google.com/" + uri[len("gs://"):]


def _reply(message: str, delta: dict | None = None, refs: list | None = None,
           images: list | None = None, artifacts: dict | None = None,
           ctx: "Context | None" = None, set_output: bool = True,
           thought: bool = False, **extra) -> Event:
    """回复。图优先以 file_data(GCS canonical_uri)承载 + 文本附下载链接:
    - refs: [{filename, version, uri?}, ...]。uri 为 gs:// 时 -> file_data part(响应体只有链接、
      不含字节,GE/前端从 GCS 拉取渲染,比 inline 快一个数量级),并在文本追加
      [文件名](https://storage.cloud.google.com/...) markdown 链接(GE 内联渲染失败时也能点开)。
    - 本轮拼不出任何 gs:// uri(本地 InMemory=memory:// / 无 uri)时 -> 回退 inline(images 字节)。
    - artifacts(不传则由 refs 推导): artifact_delta 声明,供 adk web 的 Artifacts 面板。
    传 ctx 时先清掉本轮自动累积的 artifact_delta(main.png/input/pref 等),避免 adk web 拉到原图。
    """
    refs = [r for r in (refs or []) if isinstance(r, dict)]
    if ctx is not None:
        try:
            ctx.actions.artifact_delta.clear()
        except Exception:
            pass
    if artifacts is None:
        artifacts = _artifacts_of(*refs)

    file_parts, links = [], []
    for r in refs:
        uri, fn = r.get("uri"), r.get("filename")
        if uri and uri.startswith("gs://"):
            file_parts.append(types.Part(
                file_data=types.FileData(file_uri=uri, mime_type="image/png", display_name=fn)))
            https = _gs_to_https(uri)
            if https:
                links.append(f"[{fn}]({https})")

    text = message + ("\n\n" + "  \n".join(links) if links else "")
    # thought=True:该文字 part 标为"思考"(genai 原生字段);GE 走原始 genai 事件,
    # part.thought 直达前端 → 以 thinking 样式展示,不占正式回答气泡(无需 a2a)。
    parts = [types.Part(text=text, thought=True) if thought else types.Part(text=text)]
    if file_parts:
        parts.extend(file_parts)
        _log.info("[reply] file_data x%d uri=%s", len(file_parts), file_parts[0].file_data.file_uri)
    else:
        n = 0
        for b in images or []:
            if b:
                parts.append(types.Part.from_bytes(data=b, mime_type="image/png"))
                n += 1
        if n:
            _log.info("[reply] inline x%d (no gs uri)", n)

    return Event(
        content=types.Content(role="model", parts=parts),
        # 一个节点一次调用只能产生一个 output;流式 yield 多个事件时,除一个外都要 set_output=False。
        output=({"message": message, **extra} if set_output else None),
        actions=EventActions(state_delta=delta or {}, artifact_delta=artifacts or {}),
    )


def _roles_text(cls: list[dict]) -> str:
    out = []
    for r in cls:
        s = f'第{r["index"]}张: {r.get("role")}'
        if r.get("part_hint"):
            s += f'（{r["part_hint"]}）'
        out.append(s)
    return "\n".join(out)


def _set_role(cls: list[dict], idx: int, role: str, hint: str):
    for r in cls:
        if r["index"] == idx:
            r["role"] = role
            r["part_hint"] = hint
            return
    cls.append({"index": idx, "role": role, "part_hint": hint, "reason": "user"})


def _legend_lines(parts: list[dict]) -> str:
    return "\n".join(
        f'{p["id"]}: {p["name"]}' + ("（对称）" if p.get("symmetric") else "") for p in parts
    )


def _legend_detail(parts: list[dict]) -> str:
    """带完整描述的清单,供用户核对描述(含 3D 拓扑走向)是否正确。"""
    lines = []
    for p in parts:
        sym = "（对称）" if p.get("symmetric") else ""
        desc = (p.get("description") or "").strip() or "（无描述）"
        lines.append(f'{p["id"]}: {p["name"]}{sym}\n    描述: {desc}')
    return "\n".join(lines)


def _slug(s: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in (s or "x"))[:16] or "x"


def _next_id(parts: list[dict]) -> str:
    nums = [int(p["id"][1:]) for p in parts if p["id"][1:].isdigit()]
    return f"P{(max(nums) + 1) if nums else 1}"


def _apply_actions(parts: list[dict], actions: list[dict], has_mark: bool = False) -> tuple[list[dict], list[str]]:
    notes = []
    for a in actions or []:
        op, tg = a.get("op"), a.get("targets") or []
        if op == "rename" and tg:
            for p in parts:
                if p["id"] in tg and a.get("name"):
                    p["name"] = a["name"]
            notes.append(f"改名 {tg} → {a.get('name')}")
        elif op == "delete" and tg:
            parts[:] = [p for p in parts if p["id"] not in tg]
            notes.append(f"删除 {tg}")
        elif op == "merge" and len(tg) >= 2:
            members = [p for p in parts if p["id"] in tg]
            if len(members) >= 2:
                anchor = members[0]
                boxes = []
                for m in members:
                    boxes += m.get("boxes") or []
                anchor["boxes"] = boxes
                if a.get("name"):
                    anchor["name"] = a["name"]
                parts[:] = [p for p in parts if p["id"] == anchor["id"] or p["id"] not in tg]
                notes.append(f"合并 {tg} → {anchor['id']}")
        elif op == "edit_desc" and tg:
            for p in parts:
                if p["id"] in tg and a.get("description"):
                    p["description"] = a["description"]
            notes.append(f"改描述 {tg}")
        elif op == "add":
            nid = _next_id(parts)
            parts.append({"id": nid, "name": a.get("name") or "新部件",
                          "description": a.get("description", ""), "symmetric": False, "boxes": []})
            notes.append(f"新增 {nid}(无框,可上传标注图补框)")
        elif op == "split" and tg:
            if has_mark:
                # 本轮已上传标注图 → 子件已按标注图拆出并追加(见上传处理),这里只回执
                notes.append(f"拆分 {tg}:已按上传的标注图拆出子件(见新增部件)")
            else:
                notes.append(f"拆分 {tg} 请上传一张在该部件上【框出各子件】的标注图(说明: {a.get('note')})")
    return parts, notes


async def _load_png(ctx: Context, filename: str) -> bytes | None:
    part = await ctx.load_artifact(filename=filename)
    if part and part.inline_data:
        return part.inline_data.data
    return None


async def _interpret(ctx, text, phase, legend, n_imgs):
    note = f"本轮附带 {n_imgs} 张图" if n_imgs else "本轮无新图"
    return await ctx.run_node(
        interpret, {"text": text, "phase": phase, "legend": legend, "images_note": note}
    )


async def _full_decompose(ctx, main, global_refs, user_marks):
    """decompose(+全局参考) → 合并用户标注 → annotate↔critic 自检循环。"""
    parts = (await ctx.run_node(
        decompose, {"image": main, "global_refs": global_refs}))["parts"]
    mark_notes = []
    for um in user_marks:
        mp = await ctx.run_node(detect_mark, {"main": main, "mark": um, "refs": global_refs})
        parts, note = _merge_mark(parts, mp)
        mark_notes.append({"name": mp.get("name"), **note})
    annotated = None
    for i in range(MAX_ITERS):
        annotated = await ctx.run_node(annotate, {"image": main, "parts": parts, "i": i, "display": False})
        crit = await ctx.run_node(
            critic, {"image": main, "annotated": annotated["bytes"], "parts": parts, "refs": global_refs})
        if (crit.get("complete") and not crit.get("name_fixes")
                and not crit.get("desc_fixes") and not crit.get("missing")):
            break
        parts = _apply_critique(parts, crit)
    else:
        annotated = await ctx.run_node(annotate, {"image": main, "parts": parts, "i": "final", "display": False})
    # 每轮迭代图都存进了 GCS(留痕),但都未展示;最终定稿的这张(annotated)由调用方
    # _reply(refs=[annotated["artifact"]]) 用 file_data 统一展示 —— GE 只看到这一张。
    return parts, annotated, mark_notes


async def _four_views(ctx, main, parts, part_refs, global_refs=None):
    global_refs = global_refs or []
    sem = asyncio.Semaphore(FOURVIEW_CONCURRENCY)   # 限并发,别打爆 GCS 连接池 / 被断连

    async def _one(p):
        async with sem:
            return await ctx.run_node(four_view, {"src": main, "part": p,
                                                  "refs": _refs_for(p, part_refs),
                                                  "global_refs": global_refs})
    return await asyncio.gather(*[_one(p) for p in parts])


async def _stream_fourviews(ctx, main, sel, part_refs, global_refs):
    """流式出四视图:限并发生成,【每出一张就 yield 一个事件】(独立 chunk,GE 逐张渲染)。
    实测 streaming_agent_run_with_events 是增量下发、每 chunk 只带自己那张图,所以一次请求里
    yield N 张不会撑爆响应、也不会因长时间生成而超时。最后一个事件把 phase 转 await_review。"""
    sem = asyncio.Semaphore(FOURVIEW_CONCURRENCY)

    async def _one(p):
        async with sem:
            return await ctx.run_node(four_view, {"src": main, "part": p,
                                                  "refs": _refs_for(p, part_refs),
                                                  "global_refs": global_refs})
    tasks = [asyncio.create_task(_one(p)) for p in sel]
    total, done, metas = len(tasks), 0, []
    for fut in asyncio.as_completed(tasks):
        v = await fut
        done += 1
        metas.append({k: vv for k, vv in v.items() if k != "bytes"})
        last = done == total
        delta = {"phase": "await_review", "four_views": metas} if last else {}
        msg = f"四视图 {v['id']}（{done}/{total}）"
        if last:
            msg += "　全部完成 ✅ 满意说“结束”;或“Pk 重出/去掉XX”重生成某件。"
        # 流式多事件:不设 output(一个节点最多一个 output)
        yield _reply(msg, delta, refs=[v["artifact"]], images=[v.get("bytes")], ctx=ctx, set_output=False)


# --------------------------------------------------------------------------- #
# Phase A: 一次性全自动(AUTO_CONFIRM=1,headless/命令行)
# --------------------------------------------------------------------------- #
async def _auto(ctx: Context, imgs: list[bytes]) -> Event:
    classification = None
    if len(imgs) == 1:
        main, global_refs, part_refs, user_marks = imgs[0], [], {}, []
    else:
        classification = (await ctx.run_node(classify, {"images": imgs}))["images"]
        main, global_refs, part_refs, user_marks = _assign_roles(imgs, classification)
    main = draw.to_png(main)
    global_refs = [draw.to_png(r) for r in global_refs]
    parts, annotated, mark_notes = await _full_decompose(ctx, main, global_refs, user_marks)
    legend = draw.legend_dict(parts)
    parts_ref = await _save(
        ctx, "parts.json",
        json.dumps({"parts": parts, "legend": legend}, ensure_ascii=False, indent=2).encode("utf-8"),
        "application/json")
    views = []
    if not SKIP_FOURVIEW:
        views = await _four_views(ctx, main, parts, part_refs, global_refs)
    return Event(output={
        "invocation_id": ctx.invocation_id, "classification": classification,
        "user_marks": mark_notes, "parts": parts, "legend": legend,
        "parts_artifact": parts_ref, "annotated_artifact": annotated["artifact"],
        "four_views": views,
    })


# --------------------------------------------------------------------------- #
# Phase B: 多轮对话状态机(AUTO_CONFIRM=0,adk web)
# --------------------------------------------------------------------------- #
async def _dispatch(ctx: Context, imgs: list[bytes], text: str):
    """多轮状态机(async generator:一轮里可 yield 多个事件;四视图阶段边生成边流式产出)。
    绝大多数阶段只 yield 一个事件;await_scope 用 _stream_fourviews 逐张 yield。"""
    st = ctx.state
    phase = st.get("phase", "start")

    # ---- START:接图 + 分类 ----
    if phase == "start":
        if not imgs:
            yield _reply("请先上传图片(主图,可附参考图/标注图)。")
            return
        files = []
        for i, b in enumerate(imgs):
            fn = f"input_{i}.png"
            await ctx.save_artifact(filename=fn, artifact=_png(draw.to_png(b)))
            files.append(fn)
        if len(imgs) == 1:
            cls = [{"index": 0, "role": "main", "part_hint": "", "reason": "单图"}]
        else:
            cls = (await ctx.run_node(
                classify, {"images": [draw.to_png(b) for b in imgs]}))["images"]
        msg = "我判定各图角色如下,请确认(说“确认”)或修改(如“第1张是头盔参考”):\n" + _roles_text(cls)
        # ctx=ctx:清掉本轮 input_*.png 的 artifact_delta,避免把用户上传图 echo 回去 + 撑大响应。
        yield _reply(msg, {"phase": "await_roles", "input_files": files,
                           "classification": cls}, ctx=ctx, classification=cls)
        return

    # ---- AWAIT_ROLES:确认/调整角色 → 拆解 ----
    if phase == "await_roles":
        cls = st.get("classification", [])
        files = st.get("input_files", [])
        if imgs:  # 本轮补传的图,默认全局参考,用户可再改
            base = len(files)
            for k, b in enumerate(imgs):
                fn = f"input_{base + k}.png"
                await ctx.save_artifact(filename=fn, artifact=_png(draw.to_png(b)))
                files.append(fn)
                cls.append({"index": base + k, "role": "global_ref", "part_hint": "", "reason": "新上传"})
        intent = await _interpret(ctx, text, phase, _roles_text(cls), len(imgs))
        for a in intent.get("actions") or []:
            if a.get("op") == "set_role" and a.get("image_index") is not None:
                _set_role(cls, a["image_index"], a.get("role", "global_ref"), a.get("part_hint", ""))
        if intent.get("needs_clarification"):
            yield _reply(intent["clarification"], {"classification": cls, "input_files": files})
            return
        if not intent.get("advance"):
            yield _reply("已更新:\n" + _roles_text(cls) + "\n确认无误请说“确认”。",
                         {"classification": cls, "input_files": files})
            return
        # advance → 拆解
        imgs_bytes = [await _load_png(ctx, f) for f in files]
        main, global_refs, part_refs, user_marks = _assign_roles(imgs_bytes, cls)
        main = draw.to_png(main)
        global_refs = [draw.to_png(r) for r in global_refs]
        parts, annotated, _ = await _full_decompose(ctx, main, global_refs, user_marks)
        await ctx.save_artifact(filename="main.png", artifact=_png(main))
        pref_files = {}
        for hint, lst in part_refs.items():
            fns = []
            for k, b in enumerate(lst):
                fn = f"partref_{_slug(hint)}_{k}.png"
                await ctx.save_artifact(filename=fn, artifact=_png(draw.to_png(b)))
                fns.append(fn)
            pref_files[hint] = fns
        # 持久化全局/背面参考图(global_refs 已是 to_png 后的 bytes),供后面四视图阶段画背面用。
        gref_files = []
        for k, b in enumerate(global_refs):
            fn = f"globalref_{k}.png"
            await ctx.save_artifact(filename=fn, artifact=_png(b))
            gref_files.append(fn)
        msg = ("拆解完成 ✅ 清单:\n"
               + _legend_lines(parts)
               + "\n\n确认无误请说“确认”(进入选择四视图范围);或告诉我要改什么"
                 "(改名/删/合并/拆细),也可上传框选图。\n"
                 "想核对描述(含正反面/环绕走向)可说“看描述”;要改描述说“把 Pk 描述改成…”。")
        yield _reply(msg, {"phase": "await_annotation", "parts": parts, "main_file": "main.png",
                           "part_ref_files": pref_files, "global_ref_files": gref_files,
                           "annotated_file": annotated["artifact"]["filename"]},
                     refs=[annotated["artifact"]], images=[annotated["bytes"]], ctx=ctx,
                     annotated=annotated["artifact"], parts=parts)
        return

    # 之后阶段都需要 parts + 主图
    parts = st.get("parts", [])
    main = await _load_png(ctx, st.get("main_file", "main.png"))

    # ---- AWAIT_ANNOTATION:编辑清单/加标注 → 确认 ----
    if phase == "await_annotation":
        global_refs = [await _load_png(ctx, fn) for fn in st.get("global_ref_files", [])]
        # 先解析意图(带完整描述:"看描述"能核对、"改描述"能基于现状增改)
        intent = await _interpret(ctx, text, phase, _legend_detail(parts), len(imgs))
        if intent.get("needs_clarification") and not imgs:
            yield _reply(intent["clarification"], {"parts": parts})
            return
        acts = intent.get("actions") or []
        # “拆分”意图 + 本轮上传标注图 → 上传图就是要从目标件拆出的子件:强制作为新子件追加、用说明命名。
        split_on = any(a.get("op") == "split" for a in acts)
        split_note = next((a.get("note", "") for a in acts if a.get("op") == "split"), "")
        up_notes = []
        for b in imgs:  # 本轮上传的图,当作“框出的子件”识别并并入(带参考图认得更准)
            mp = await ctx.run_node(detect_mark, {"main": main, "mark": draw.to_png(b), "refs": global_refs})
            if split_note:
                mp["description"] = ((mp.get("description") or "") + "。" + split_note).strip("。")
            parts, note = _merge_mark(parts, mp, force_add=split_on)
            if note.get("action") == "added":
                up_notes.append(f"据标注图新增 {note.get('id')}:{mp.get('name')}")
            elif note.get("action") == "merged":
                up_notes.append(f"据标注图并入 {note.get('into')}(改名 {mp.get('name')})")
        parts, notes = _apply_actions(parts, acts, has_mark=bool(imgs))
        notes = up_notes + notes
        # 查看描述:纯文本返回完整描述清单(含 3D 拓扑),供你核对;顺带回显本轮的改动。
        if any(a.get("op") == "show" for a in acts):
            tail = ("\n(本轮改动: " + "; ".join(notes) + ")") if notes else ""
            yield _reply("当前部件描述清单(核对后可说“把 Pk 描述改成…”修改,或说“确认”继续):\n"
                         + _legend_detail(parts) + tail, {"parts": parts})
            return
        ann = await ctx.run_node(annotate, {"image": main, "parts": parts, "i": "edit"})
        af = ann["artifact"]["filename"]
        if intent.get("advance"):
            head = ("(" + "; ".join(notes) + ")\n") if notes else ""
            yield _reply(head + "好的,进入选择范围。要给哪些部件出四视图?说“全部”或列出编号(如 P1,P4)。\n"
                         + _legend_lines(parts),
                         {"phase": "await_scope", "parts": parts, "annotated_file": af},
                         refs=[ann["artifact"]], images=[ann["bytes"]], ctx=ctx,
                         annotated=ann["artifact"])
            return
        tail = ("\n(" + "; ".join(notes) + ")") if notes else ""
        yield _reply("已更新标注:\n" + _legend_lines(parts)
                     + "\n还要改吗?满意请说“确认”。" + tail,
                     {"parts": parts, "annotated_file": af},
                     refs=[ann["artifact"]], images=[ann["bytes"]], ctx=ctx,
                     annotated=ann["artifact"], parts=parts)
        return

    # ---- AWAIT_SCOPE:选范围 → 流式逐张出四视图(一次请求自动出完) ----
    if phase == "await_scope":
        intent = await _interpret(ctx, text, phase, _legend_detail(parts), len(imgs))
        if any(a.get("op") == "show" for a in intent.get("actions") or []):
            yield _reply("当前部件描述清单:\n" + _legend_detail(parts)
                         + "\n\n(选范围阶段。说“全部”或列出编号出四视图。)", {})
            return
        ids = None
        for a in intent.get("actions") or []:
            if a.get("op") == "select":
                ids = [p["id"] for p in parts] if a.get("select_all") else (a.get("targets") or None)
        if ids is None:
            if intent.get("advance"):
                ids = [p["id"] for p in parts]
            else:
                yield _reply("要给哪些部件出四视图?说“全部”或列出编号。\n" + _legend_lines(parts), {})
                return
        sel = [p for p in parts if p["id"] in ids]
        if not sel:
            yield _reply("没找到要出的部件,请说编号或“全部”。\n" + _legend_lines(parts), {})
            return
        pref_files = st.get("part_ref_files", {})
        part_refs = {h: [await _load_png(ctx, fn) for fn in fns] for h, fns in pref_files.items()}
        global_refs = [await _load_png(ctx, fn) for fn in st.get("global_ref_files", [])]
        # 注意:这里【不能】标 thought——实测轮首带 thought 事件时,GE 疑似进入"思考中"模式,
        # 把整轮 buffer 到结束才渲染,逐张流式渐显失效(A/B 验证中,见 docs/thinking-and-thought.md §7)。
        yield _reply(f"开始生成 {len(sel)} 件四视图,逐张给你(生成中请稍候)…", {},
                     set_output=False)
        async for ev in _stream_fourviews(ctx, main, sel, part_refs, global_refs):
            yield ev
        return

    # ---- AWAIT_REVIEW:重出 / 结束 ----
    if phase == "await_review":
        intent = await _interpret(ctx, text, phase, _legend_detail(parts), len(imgs))
        acts = intent.get("actions") or []
        if any(a.get("op") == "show" for a in acts):
            yield _reply("当前部件描述清单:\n" + _legend_detail(parts), {})
            return
        # 重出某些件(也逐张流式)
        regen_ids, note = [], ""
        for a in acts:
            if a.get("op") == "regenerate":
                regen_ids += a.get("targets") or []
                note = a.get("note") or note
        if regen_ids:
            sel = [p for p in parts if p["id"] in regen_ids]
            extra = [draw.to_png(b) for b in imgs]  # 本轮补的部件特写
            global_refs = [await _load_png(ctx, fn) for fn in st.get("global_ref_files", [])]
            for p in sel:
                # note(用户要改的)作为独立的 extra_req 传入,不再拼进 description
                # —— 描述是"以图为准的辅助",额外要求才是"要主动执行的修改"。
                res = await ctx.run_node(four_view, {"src": main, "part": p, "extra_req": note,
                                                     "refs": extra, "global_refs": global_refs})
                yield _reply(f"已重生成 {res['id']}。还要改说“Pk …”,满意说“结束”。", {},
                             refs=[res["artifact"]], images=[res.get("bytes")], ctx=ctx, set_output=False)
            return
        # 结束
        if intent.get("advance"):
            legend = draw.legend_dict(parts)
            parts_ref = await _save(
                ctx, "parts.json",
                json.dumps({"parts": parts, "legend": legend}, ensure_ascii=False, indent=2).encode("utf-8"),
                "application/json")
            yield _reply("完成 ✅ 已输出 parts.json + 标注图 + 四视图(见 Artifacts)。",
                         {"phase": "done"}, parts=parts, legend=legend, parts_artifact=parts_ref)
            return
        yield _reply("满意说“结束”;要重出说“Pk …(要求)”。", {})
        return

    if phase == "done":
        yield _reply("本轮已完成。要重新拆图请开新会话或重新上传图片。", {"phase": "start"})
        return

    yield _reply(f"未知阶段: {phase}", {"phase": "start"})


# --------------------------------------------------------------------------- #
# Root:AUTO_CONFIRM=1 → 一次性;否则 → 多轮状态机
# --------------------------------------------------------------------------- #
@node(rerun_on_resume=True)
async def pipeline(ctx: Context, node_input):
    imgs = await _collect_images(ctx, node_input)   # inline + 插件存的上传 artifact
    text = _user_text(node_input) if hasattr(node_input, "parts") else ""

    # 诊断:打印本轮 message 结构(排查 GE 传图问题)。上线可删。
    try:
        _parts = getattr(node_input, "parts", None) or []
        _fields = [
            [k for k in ("text", "inline_data", "file_data", "function_call",
                         "function_response") if getattr(p, k, None) is not None]
            for p in _parts
        ]
        _texts = [(getattr(p, "text", None) or "")[:800] for p in _parts]
        _log.info("[DIAG] imgs=%d parts_fields=%s", len(imgs), _fields)
        for _i, _t in enumerate(_texts):
            _log.info("[DIAG] part[%d].text=%r", _i, _t)
    except Exception as e:
        _log.info("[DIAG] failed: %r", e)

    if AUTO_CONFIRM:
        if not imgs:
            yield Event(output={"error": "no input image found in request"})
            return
        yield await _auto(ctx, imgs)
        return
    # 流式:把状态机 yield 的每个事件逐个上抛(四视图边生成边到)。
    async for ev in _dispatch(ctx, imgs, text):
        yield ev
