# legou-image-decompose

用 **Google ADK 2.0 动态工作流** 实现的「角色概念图 → 拆图 → 标注 → 自检 → 四视图」流水线,面向 3D 建模拆图场景。

核心特点:
- **多图输入**:一次可传 主图 + 参考图(其他角度 / 部件特写)+ 用户手绘标注图,由 `classify` 自动判定角色。
- **拆图**:`gemini-3.5-flash` 看图输出结构化部件清单(含 **bbox 坐标** 与 **左右对称** 标记),温度 0.2。
- **标注(纯代码)**:PIL 按 bbox 画框 + 短 `P1/P2` 标签(最小遮挡);组件全名(legend)作为**文本**随数据流走,不烤进图。
- **自检闭环(critic)**:Gemini 看 原图+标注图+清单,**名称错→直接改名**、**漏标→给 bbox 追加新框**,干净即退出。
- **用户标注合并**:识别用户框/圈出的部件;与已有部件重叠(IoU≥0.4)则**合并去重**,否则追加。
- **四视图**:按 bbox **抠出该部件**当比例锚点(+ 绑定的部件参考图)喂 `gemini-3-pro-image`(Nano Banana Pro),保证**组件自身比例不失真**。
- **落盘**:标注图、各部件四视图、`parts.json`(含描述文本 + legend)一并输出到 GCS 或本地。

## 流程

```
多图 ─▶ classify(判定 主图/全局参考/部件参考/用户标注)
          │  (Phase A: AUTO_CONFIRM 自动采纳;Phase B 将做 adk web 交互确认)
          ▼
     decompose(主图 + 全局参考 → parts: id/name/description/symmetric/boxes)
          ▼
     用户标注 → detect_mark → _merge_mark(去重合并进 parts)
          │
          ▼  ┌──────────── loop (≤ MAX_ITERS) ────────────┐
     annotate(PIL 画 P 框) ─▶ critic ──complete?──no─(改名/补漏)─┘
          │ yes
          ▼
     four_view(每部件: 裁切图 + 绑定参考图, 并发) ─▶ GCS / 本地
          ▼
     parts.json(描述+legend) + 标注图 + 四视图
```

整个闭环就是 [`decompose_agent/nodes.py`](decompose_agent/nodes.py) 里 `pipeline` 节点的一段普通 `for` 循环 —— 这是 ADK 2.0 动态工作流相对 1.x `LoopAgent` + `escalate` 的主要简化。

## 目录

```
legou-image-decompose/
├── decompose_agent/
│   ├── agent.py      # root_agent = Workflow([(START, pipeline)])
│   ├── nodes.py      # classify / detect_mark / decompose / annotate / critic / four_view / pipeline
│   ├── prompts.py    # 所有面向模型的提示词(拆图/分类/标注识别/critic/四视图)
│   ├── draw.py       # PIL 画框、裁切(比例锚点)、IoU、legend
│   ├── gemini.py     # google-genai 封装(结构化 JSON + 生图,支持 temperature)
│   ├── gcs.py        # 输出(PNG + JSON),GCS / 本地 / mock 自动切换
│   ├── schemas.py    # Pydantic: Part / Parts / Critique / ImageRoles / MissingPart ...
│   ├── mock.py       # 离线 mock 后端
│   └── config.py     # 模型 id、温度、开关、惰性 client
├── run_local.py      # 命令行跑法(支持多图)
├── output/           # 拷出来方便看的样例产物(git 忽略 *.png)
├── requirements.txt
└── .env.example
```

## 前置条件

- 一个启用了 **Billing** 的 GCP 项目(脚本会自动开启 Vertex AI / Storage / Discovery Engine API)
- `gcloud` CLI 已登录且配好 ADC:
  ```bash
  gcloud auth login
  gcloud auth application-default login
  ```
- Python ≥ 3.11(无需 API Key,鉴权全走 ADC)

## 一键部署(Agent Engine,可选注册 Gemini Enterprise)

```bash
# 部署到你的项目(自动:开API → 建桶 → 双授权 → 部署引擎)
bash deploy.sh <PROJECT_ID>

# 部署并注册到 Gemini Enterprise(APP_ID 可用 agents-cli publish gemini-enterprise --list 查看)
bash deploy.sh <PROJECT_ID> --ge <GE_APP_ID>

# 更新已部署的引擎(原地更新,GE 无需重新注册)
bash deploy.sh <PROJECT_ID> --engine-id <ENGINE_ID>
```

部署完成后在输出的 Playground 链接里即可对话测试;资源创建细节见 `setup.sh`
(桶需给运行时 SA **写** + GE SA **读** 双授权,脚本已自动处理)。

## 本地快速开始

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env        # 填 GOOGLE_CLOUD_PROJECT / GOOGLE_CLOUD_LOCATION / GCS_BUCKET
gcloud auth application-default login   # Vertex AI + GCS 共用 ADC 凭证

# 单图
python run_local.py main.jpg
# 多图:主图 + 参考图 + 用户标注图(角色自动判定)
python run_local.py main.jpg ref_headpiece.png marked.png

# 可视化调试(在本目录的上一级运行)
adk web .
```

> 模型:`TEXT_MODEL=gemini-3.5-flash`(拆图/分类/critic)、`IMAGE_MODEL=gemini-3-pro-image`(四视图,即 Nano Banana Pro)。
> ⚠️ Vertex 上 Nano Banana Pro 的 id 是 `gemini-3-pro-image`(**无** `-preview`)。

## 环境变量 / 开关

| 变量 | 作用 | 默认 |
|---|---|---|
| `GOOGLE_CLOUD_PROJECT` / `GOOGLE_CLOUD_LOCATION` | Vertex AI(ADC 鉴权,无需 API key) | — / `global` 建议 |
| `GCS_BUCKET` | 输出 bucket | — |
| `TEXT_MODEL` / `IMAGE_MODEL` | 文本 / 图像模型 id | `gemini-3.5-flash` / `gemini-3-pro-image` |
| `TEXT_TEMPERATURE` | 文本模型温度 | `0.2` |
| `MAX_ITERS` | annotate↔critic 闭环上限 | `3` |
| `SKIP_FOURVIEW=1` | 只跑到 critic,不生成四视图(省钱 dry run) | 关 |
| `LOCAL_OUTPUT_DIR=/dir` | **真实模型**但把图/JSON 写本地(绕开 GCS,如账单关闭时) | 关 |
| `AUTO_CONFIRM` | 多图角色分类自动采纳(Phase A);Phase B 的 HITL 会读它 | 开 |
| `MOCK=1` / `MOCK_OUT=dir` / `MOCK_FAIL_ITERS=N` | 离线 mock(见下) | 关 |

## 输出

`run_local.py` 打印最终 JSON;同时在输出目录写 `parts.json` + 标注图 + 四视图:

```json
{
  "run_dir": "decompose/<invocation_id>",
  "iterations": 2,
  "classification": [{"index": 0, "role": "main"}, {"index": 1, "role": "part_ref", "part_hint": "角"}],
  "user_marks": [{"name": "腰佩", "action": "merged", "into": "P10", "iou": 0.94}],
  "parts": [{"id": "P1", "name": "...", "description": "...", "symmetric": false, "boxes": [[y0,x0,y1,x1]]}],
  "legend": {"P1": "...", "P2": "..."},
  "parts_uri": "gs://.../parts.json",
  "annotated_uri": "gs://.../annotated_iter1.png",
  "four_views": [{"id": "P1", "name": "...", "uri": "gs://.../fourview_P1.png"}]
}
```

产物目录结构:
```
<run_dir>/
├── parts.json              # 部件清单(含 description 文本)+ legend
├── annotated_iter*.png     # 标注图(每轮一张)
└── fourview_P1.png ...     # 各部件四视图
```

## 关键设计点

- **bbox 驱动**:decompose 直接出坐标 → 标注用 **PIL 画框**(准、免费、确定性),而非让图像模型画框;坐标还用于**四视图抠图比例锚点**。
- **对称件算一件**:左右成对(肩甲/护臂/护腿…)`symmetric=true`、`boxes` 给两个框、同一个 P 标签。
- **四视图只喂裁切图**:不喂整张原图,避免图像模型重绘整个角色;裁切图自带该部件真实长宽比。
- **参考图两级**:全局参考进 `decompose`;部件参考按名字绑定进对应部件的 `four_view`。
- **重试 / 可恢复**:各 LLM/生图节点带 `RetryConfig`;`pipeline` 设 `rerun_on_resume=True`,配合 ADK 2.0 自动 checkpoint,resume 跳过已成功节点;GCS 目录用 `ctx.invocation_id` 命名,路径稳定。
- **bytes 传递**:当前 `InMemoryRunner` 节点间直接传 bytes。换持久化/分布式 SessionService 时,建议节点只返回 URI、下游按需重拉,避免 checkpoint 膨胀。

## Mock 模式(零成本、不连 GCP)

不烧钱、不需要 project/bucket,就能端到端验证数据流和闭环。Gemini 调用换成固定 JSON,Nano Banana Pro 换成 stdlib 纯色占位 PNG,输出写本地 `mock_out/`。(注:`annotate` 本身是真实 PIL 画框,mock 只替换 LLM/生图。)

```bash
MOCK=1 python run_local.py main.jpg                        # 跑一遍
MOCK=1 MOCK_FAIL_ITERS=1 python run_local.py main.jpg      # critic 先报“没标全”,循环 2 轮
```

## 已知事项 / 路线

- **Phase B(待做)**:把多图角色确认做成 `adk web` 里真正的 HITL 暂停(`RequestInput`,`AUTO_CONFIRM=0` 生效)。当前 Phase A 是自动采纳分类结果。
- **裁切质量**:四视图裁切依赖 bbox 贴合;若某框与邻件重叠,裁切图可能夹带邻件。必要时可加掩膜抠图 / 收紧框。
- **GCS 账单**:若项目结算关闭,GCS 上传会 403;临时用 `LOCAL_OUTPUT_DIR` 写本地,恢复后去掉即可(代码不变)。
```
