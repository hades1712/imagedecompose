#!/usr/bin/env bash
# setup.sh — 一次性创建/配置本 agent 需要的 GCP 资源(可重复执行,幂等)。
# 用法: bash setup.sh <PROJECT_ID> [REGION] [BUCKET]
# 做三件事: ①开 API ②建 artifact 桶 ③给两个服务代理授桶权限(运行时写 + GE 读)
set -euo pipefail

PROJECT_ID="${1:?用法: bash setup.sh <PROJECT_ID> [REGION] [BUCKET]}"
REGION="${2:-us-central1}"
BUCKET="${3:-${PROJECT_ID}-image-decompose}"

echo "== [setup] project=${PROJECT_ID} region=${REGION} bucket=gs://${BUCKET}"

# ① 启用所需 API
gcloud services enable aiplatform.googleapis.com storage.googleapis.com \
  discoveryengine.googleapis.com --project="${PROJECT_ID}"

PN=$(gcloud projects describe "${PROJECT_ID}" --format='value(projectNumber)')
echo "== [setup] projectNumber=${PN}"

# ② artifact 桶(不存在才建)
if ! gsutil ls -b "gs://${BUCKET}" >/dev/null 2>&1; then
  gsutil mb -l "${REGION}" -p "${PROJECT_ID}" "gs://${BUCKET}"
  echo "== [setup] 已创建桶 gs://${BUCKET}"
else
  echo "== [setup] 桶已存在,跳过创建"
fi

# 预创建服务代理(新项目里它们在首次使用前不存在,直接授权会失败)
gcloud beta services identity create --service=aiplatform.googleapis.com \
  --project="${PROJECT_ID}" >/dev/null 2>&1 || true
gcloud beta services identity create --service=discoveryengine.googleapis.com \
  --project="${PROJECT_ID}" >/dev/null 2>&1 || true

# ③ 双授权(踩坑结论:两个都要,缺一不可)
#    - Agent Engine 运行时 SA 需【写】:save_artifact 存 上传图/标注图/四视图;缺它 → 403,GE 报错
#    - GE(Discovery Engine)SA 需【读】:GE 渲染时按 artifact_delta 读图;缺它 → 图闪现后消失
grant() {  # grant <sa> <role> ;新项目 SA 可能延迟出现,失败仅告警(首次部署后重跑 setup.sh 即可)
  gsutil iam ch "serviceAccount:$1:$2" "gs://${BUCKET}" 2>/dev/null \
    && echo "== [setup] 已授权 $1 -> $2" \
    || echo "!! [setup] 授权 $1 失败(该服务代理可能尚未创建;首次部署后请重跑 setup.sh)"
}
grant "service-${PN}@gcp-sa-aiplatform-re.iam.gserviceaccount.com"  "roles/storage.objectAdmin"
grant "service-${PN}@gcp-sa-discoveryengine.iam.gserviceaccount.com" "roles/storage.objectViewer"

echo "== [setup] 完成 ✅"
