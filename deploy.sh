#!/usr/bin/env bash
# deploy.sh — 一键部署到 Vertex AI Agent Engine,可选注册到 Gemini Enterprise。
#
# 用法:
#   bash deploy.sh <PROJECT_ID> [--region R] [--bucket B] [--engine-id ID] [--ge GE_APP_ID]
#                  [--display-name NAME]
#
#   <PROJECT_ID>      目标 GCP 项目(必填)
#   --region          部署区域,默认 us-central1(不能 global;模型自走 global)
#   --bucket          artifact 桶名,默认 <PROJECT_ID>-image-decompose(自动创建)
#   --engine-id       已有 reasoningEngine ID → 原地更新;省略则新建引擎
#   --ge              Gemini Enterprise App(engine)ID 或完整资源名 → 部署后自动注册
#   --display-name    引擎显示名,默认 image-decompose
#
# 无密钥:鉴权走 gcloud ADC(先 `gcloud auth login` + `gcloud auth application-default login`)。
set -euo pipefail
cd "$(dirname "$0")"

PROJECT_ID="${1:?用法: bash deploy.sh <PROJECT_ID> [--region R] [--bucket B] [--engine-id ID] [--ge APP_ID]}"
shift
REGION="us-central1"; BUCKET=""; ENGINE_ID=""; GE_APP=""; DISPLAY="image-decompose"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --region)       REGION="$2"; shift 2 ;;
    --bucket)       BUCKET="$2"; shift 2 ;;
    --engine-id)    ENGINE_ID="$2"; shift 2 ;;
    --ge)           GE_APP="$2"; shift 2 ;;
    --display-name) DISPLAY="$2"; shift 2 ;;
    *) echo "未知参数: $1"; exit 1 ;;
  esac
done
BUCKET="${BUCKET:-${PROJECT_ID}-image-decompose}"

echo "== [deploy] project=${PROJECT_ID} region=${REGION} bucket=gs://${BUCKET} engine=${ENGINE_ID:-新建}"

# 1) GCP 资源(API/桶/双授权,幂等)
bash setup.sh "${PROJECT_ID}" "${REGION}" "${BUCKET}"

# 2) 生成运行时 .env(adk deploy 会打包 agent 目录内的 .env;无任何密钥)
cat > decompose_agent/.env <<EOF
GOOGLE_CLOUD_PROJECT=${PROJECT_ID}
GOOGLE_CLOUD_LOCATION=${REGION}
MODEL_LOCATION=global
GCS_BUCKET=${BUCKET}
TEXT_MODEL=gemini-3.5-flash
IMAGE_MODEL=gemini-3-pro-image
AUTO_CONFIRM=0
GOOGLE_CLOUD_AGENT_ENGINE_ENABLE_TELEMETRY=true
ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS=false
EOF
echo "== [deploy] 已生成 decompose_agent/.env"

# 3) 本地部署工具链(独立 venv,不污染系统环境)
VENV=".deploy_venv"
if [[ ! -x "${VENV}/bin/python" ]]; then
  python3 -m venv "${VENV}"
  "${VENV}/bin/pip" -q install --upgrade pip
fi
"${VENV}/bin/pip" -q install "google-adk>=2.2.0" "google-cloud-aiplatform[agent_engines]" \
  google-genai pillow python-dotenv "a2a-sdk>=0.3.4,<0.4" google-cloud-storage "pydantic>=2"

# 4) 部署(--engine-id 给了就原地更新,否则新建)
ARGS=( --project="${PROJECT_ID}" --region="${REGION}" --display_name="${DISPLAY}"
       --artifact_service_uri="gs://${BUCKET}" )
[[ -n "${ENGINE_ID}" ]] && ARGS+=( --agent_engine_id="${ENGINE_ID}" )
LOG=$(mktemp)
"${VENV}/bin/python" -m google.adk.cli deploy agent_engine "${ARGS[@]}" decompose_agent | tee "${LOG}"

RESOURCE=$(grep -oE 'projects/[^ ]+/reasoningEngines/[0-9]+' "${LOG}" | tail -1)
[[ -n "${RESOURCE}" ]] || { echo "!! 未能从输出解析 reasoningEngine 资源名,部署可能失败"; exit 1; }
echo "== [deploy] 引擎: ${RESOURCE}"

# 记元数据(agents-cli publish 默认读它;也方便下次 --engine-id 原地更新)
cat > deployment_metadata.json <<EOF
{"remote_agent_runtime_id": "${RESOURCE}", "deployment_target": "agent_runtime"}
EOF

# 5) 部署会触发服务代理创建 → 复跑一次授权,把 setup 阶段可能失败的补上
bash setup.sh "${PROJECT_ID}" "${REGION}" "${BUCKET}" | grep -E "授权|失败" || true

# 6) 可选:注册到 Gemini Enterprise
if [[ -n "${GE_APP}" ]]; then
  echo "== [deploy] 注册到 Gemini Enterprise: ${GE_APP}"
  "${VENV}/bin/pip" -q install google-agents-cli uv
  "${VENV}/bin/agents-cli" publish gemini-enterprise \
    --agent-runtime-id "${RESOURCE}" \
    --gemini-enterprise-app-id "${GE_APP}" \
    --display-name "${DISPLAY}" \
    --description "角色概念图 → 部件拆解 → 标注自检 → 四视图(3D 建模拆图助手)" \
    --project "${PROJECT_ID}" \
    --registration-type adk \
    --deployment-target agent_runtime
  echo "== [deploy] GE 注册完成"
else
  echo "== [deploy] 未指定 --ge,跳过 GE 注册。之后可在 GE 控制台用上面的资源名手动注册,"
  echo "            或重跑: bash deploy.sh ${PROJECT_ID} --engine-id ${RESOURCE##*/} --ge <GE_APP_ID>"
fi

echo ""
echo "🎉 完成。Playground:"
echo "   https://console.cloud.google.com/vertex-ai/agents/agent-engines/locations/${REGION}/agent-engines/${RESOURCE##*/}/playground?project=${PROJECT_ID}"
