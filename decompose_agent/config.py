"""Central config: model ids, GCS bucket, and lazily-built clients.

Clients are lazy so the package can be imported (e.g. by `adk web` discovery,
or tests) without credentials present. They are only built on first real use.
"""
from __future__ import annotations

import os
from functools import lru_cache

# --- Models -----------------------------------------------------------------
# Text/multimodal reasoning model used for decomposition + self-check.
TEXT_MODEL = os.getenv("TEXT_MODEL", "gemini-3.5-flash")
# Image model = Nano Banana Pro (on Vertex the GA id is gemini-3-pro-image).
IMAGE_MODEL = os.getenv("IMAGE_MODEL", "gemini-3-pro-image")

# 模型调用的 location,独立于 Agent Engine 部署 region。
# 关键:gemini-3-pro-image 等只在 `global` 提供;而 Agent Engine 部署的 --region
# 不支持 global(且会 override GOOGLE_CLOUD_LOCATION)。所以模型 location 单独用
# MODEL_LOCATION(默认 global),【不读 GOOGLE_CLOUD_LOCATION】,两者互不干扰。
MODEL_LOCATION = os.getenv("MODEL_LOCATION", "global")

# --- Pipeline knobs ---------------------------------------------------------
MAX_ITERS = int(os.getenv("MAX_ITERS", "3"))          # annotate<->critic loop cap
ANNOTATE_RETRIES = int(os.getenv("ANNOTATE_RETRIES", "3"))
CRITIC_RETRIES = int(os.getenv("CRITIC_RETRIES", "2"))
FOURVIEW_RETRIES = int(os.getenv("FOURVIEW_RETRIES", "3"))
# 四视图并发上限(避免同时太多请求打爆 GCS 连接池 / 被 Server disconnected)。
FOURVIEW_CONCURRENCY = int(os.getenv("FOURVIEW_CONCURRENCY", "4"))
# 每轮最多返回几件四视图(避免一条响应塞太多图字节导致 GE 渲染不出;剩下的说“下一批”继续)。
FOURVIEW_BATCH = int(os.getenv("FOURVIEW_BATCH", "6"))

# Sampling temperature for the text model (decompose / critic).
TEXT_TEMPERATURE = float(os.getenv("TEXT_TEMPERATURE", "0.2"))

# Skip the four-view fan-out (cheap dry run: only decompose + annotate + critic).
SKIP_FOURVIEW = os.getenv("SKIP_FOURVIEW", "0").lower() in ("1", "true", "yes")

# Auto-accept the image-role classification (main/reference) without pausing.
# True = headless-friendly (Phase A). Phase B's HITL confirm will honor False.
AUTO_CONFIRM = os.getenv("AUTO_CONFIRM", "1").lower() in ("1", "true", "yes")

# Font for drawing P-labels on the annotated image (ASCII labels, any TTF works).
FONT_PATH = os.getenv("FONT_PATH", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")

# --- GCS --------------------------------------------------------------------
GCS_BUCKET = os.getenv("GCS_BUCKET")                   # required at runtime (unless MOCK)

# Gemini Enterprise 上传的图存在 artifact 桶的 <GE_APP_NAME> 前缀下(= 部署目录名 /
# --gemini_enterprise_app_name),而运行时 ctx 默认用 App.name 取,两者不一致会取不到。
# 用它显式定位 GE 存的上传图。默认与 agent 目录名一致。
GE_APP_NAME = os.getenv("GE_APP_NAME", "decompose_agent")

# --- Mock mode --------------------------------------------------------------
MOCK = os.getenv("MOCK", "0").lower() in ("1", "true", "yes")
MOCK_OUT = os.getenv("MOCK_OUT", "mock_out")           # local dir for fake uploads

# --- Local output (REAL Gemini, but write images to disk instead of GCS) -----
# Set LOCAL_OUTPUT_DIR=/some/dir to bypass GCS (e.g. when GCS billing is off).
LOCAL_OUTPUT_DIR = os.getenv("LOCAL_OUTPUT_DIR")


@lru_cache(maxsize=1)
def get_genai_client():
    """google-genai client(Vertex AI + ADC 鉴权,无 API key)。

    模型 location 固定用 MODEL_LOCATION(默认 global),【不受】部署 region 影响 ——
    这样 Agent Engine 用 us-central1 部署时,模型仍走 global(gemini-3-pro-image 需要)。
    project 优先用 GOOGLE_CLOUD_PROJECT。
    """
    from google import genai

    return genai.Client(
        vertexai=True,
        project=os.environ.get("GOOGLE_CLOUD_PROJECT"),
        location=MODEL_LOCATION,   # global,独立于部署 region
    )


@lru_cache(maxsize=1)
def get_storage_client():
    from google.cloud import storage

    return storage.Client()
