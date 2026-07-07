"""上传文件插件。

标准的 SaveFilesAsArtifactsPlugin 只处理 inline_data;而 Gemini Enterprise 上传的
图片是以 **file_data(GCS URI)** 形式传来的。本插件扩展成两种都处理:
  - inline_data(本地 adk web / SDK 直传)   -> 直接存 artifact
  - file_data(GE 上传, gs:// URI)          -> 从 GCS 下载 bytes 后存 artifact
存好后把该 part 替换成文本占位符 `[Uploaded Artifact: "文件名"]`,pipeline 据此
用 load_artifact 取回图片处理(参考 nanobananaagent 的做法)。
"""
from __future__ import annotations

import copy
import logging
import os
import urllib.parse

from google.adk.plugins.save_files_as_artifacts_plugin import SaveFilesAsArtifactsPlugin
from google.genai import types

logger = logging.getLogger("decompose_agent")


class UploadFilesPlugin(SaveFilesAsArtifactsPlugin):
    async def on_user_message_callback(self, *, invocation_context, user_message):
        if not invocation_context.artifact_service or not user_message.parts:
            return None

        new_parts = []
        pending_delta: dict[str, int] = {}
        modified = False

        for i, part in enumerate(user_message.parts):
            if part.inline_data is None and part.file_data is None:
                new_parts.append(part)
                continue
            try:
                if part.inline_data is not None:
                    fn = part.inline_data.display_name or (
                        f"upload_{invocation_context.invocation_id}_{i}.png"
                    )
                    artifact_part = copy.copy(part)
                else:
                    fd = part.file_data
                    fn = fd.display_name or (
                        os.path.basename(urllib.parse.urlparse(fd.file_uri).path)
                        or f"upload_{i}.png"
                    )
                    parsed = urllib.parse.urlparse(fd.file_uri)
                    if parsed.scheme.lower() != "gs":
                        new_parts.append(part)
                        continue
                    from google.cloud import storage

                    data = (
                        storage.Client()
                        .bucket(parsed.netloc)
                        .blob(parsed.path.lstrip("/"))
                        .download_as_bytes()
                    )
                    artifact_part = types.Part(
                        inline_data=types.Blob(
                            data=data, mime_type=fd.mime_type or "image/png"
                        )
                    )

                version = await invocation_context.artifact_service.save_artifact(
                    app_name=invocation_context.app_name,
                    user_id=invocation_context.user_id,
                    session_id=invocation_context.session.id,
                    filename=fn,
                    artifact=artifact_part,
                )
                new_parts.append(types.Part(text=f'[Uploaded Artifact: "{fn}"]'))
                pending_delta[fn] = version
                modified = True
                logger.info("[upload] saved artifact %r v%s", fn, version)
            except Exception as e:
                logger.error("[upload] failed part %d: %r", i, e)
                new_parts.append(part)

        if modified:
            st = invocation_context.session.state
            st.setdefault(self.name + ":pending_delta", {})
            st[self.name + ":pending_delta"] |= pending_delta
            return types.Content(role=user_message.role, parts=new_parts)
        return None
