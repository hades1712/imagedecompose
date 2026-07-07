"""Root。`adk web` / `adk deploy` 优先加载 `app`(带 plugin),否则用 `root_agent`。

图不是纯 Workflow —— 用 App 包一层挂 UploadFilesPlugin,才能接住 GE 上传的文件
(file_data / inline_data)存成 artifact,pipeline 再从 artifact 取图处理。
"""
from __future__ import annotations

import logging
import os

# 轻量日志:包被 adk deploy/adk web 导入时执行。Agent Engine 自动把 stdout 收进 Cloud Logging,
# 于是 nodes 里的 [reply] file_data/inline、[upload] DIAG 等 _log.info 都能在 Cloud Logging 看到。
# basicConfig 只在 root 无 handler 时生效;再对本项目 logger 显式放开级别(可用 LOG_LEVEL 调)。
logging.basicConfig(level=logging.INFO)
logging.getLogger("decompose_agent").setLevel(
    getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO)
)

from google.adk.apps import App
from google.adk.workflow import START, Workflow

from .nodes import pipeline
from .plugins import UploadFilesPlugin

# name 必须与 agent 加载目录名一致(decompose_agent)。
# Runner 用 App.name 作 app_name,而 GE / artifact 存储按加载目录名(decompose_agent)。
# 两者不一致 → ADK 报 "App name mismatch",且 ctx.load_artifact 用错前缀取不到 GE 上传图。
root_agent = Workflow(
    name="decompose_agent",
    edges=[(START, pipeline)],
)

app = App(
    name="decompose_agent",
    root_agent=root_agent,
    plugins=[UploadFilesPlugin()],
)
