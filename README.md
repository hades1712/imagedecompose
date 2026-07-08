# Image Decompose Assistant · 拆图助手

**[English](#english) | [中文](#中文)**

One character concept image + a short conversation → a full set of model-ready part assets.
一张角色概念图,聊几句,拿到可直接建模的全套拆件资产。

---

<a id="english"></a>
## English

Built for 3D modeling / art teams: upload a character concept image and the agent decomposes it into individually modelable parts (with bounding boxes and symmetry flags), draws an annotated image for you to review and edit, then generates an **orthographic four-view sheet** (front/back/left/right) for every part — all through multi-turn conversation. Deploys to Vertex AI Agent Engine and registers into **Gemini Enterprise**.

Powered by **Google ADK 2.0 dynamic workflow** + **Nano Banana Pro (gemini-3-pro-image)**.

### ✨ What you get

- **Decompose in one sentence**: upload a concept image → get a part list (P1 head, P2 pauldron, …), each with a name, a modelable description (including 3D topology like "wraps around the waist" / "extends over the back"), bbox coordinates and a symmetry flag;
- **Review via annotated image**: precise PIL-drawn boxes; edit conversationally — rename / delete / merge / **split** (upload a marked image to carve out sub-parts) / view & edit descriptions;
- **Four-views stream in one by one**: say "all" and each part's four-view sheet appears as it finishes; unhappy with one? "Redo P5, proportions are squashed" regenerates it with your note;
- **Accurate back sides**: attach a back/other-angle reference image — decomposition, self-check and four-view generation all use it for surfaces invisible in the main image;
- **Visible reasoning**: the model's thinking streams in during decomposition and self-check;
- **Complete deliverables**: `parts.json` (structured list) + annotated image + all four-view sheets, stored in GCS.

### 🗣️ Conversation flow (inside Gemini Enterprise)

```
🧑 upload concept image (+ optional back-view reference)
🤖 classifies image roles, asks you to confirm
🧑 "confirm"                    → 🤖 decompose + self-check → annotated image + part list
🧑 edit the list (repeatable): rename / delete / merge / split / view & edit descriptions
🧑 "confirm" → "all" or "P1,P4" → 🤖 four-view sheets stream in one by one
🧑 "redo P5, remove the extra skirt" (repeatable) / "done"
🤖 done ✅ parts.json + annotated image + all four-views
```

### 🚀 One-command deploy

**Prerequisites**: a GCP project with billing enabled; `gcloud` logged in with ADC (`gcloud auth login && gcloud auth application-default login`); Python ≥ 3.11. No API keys required.

```bash
# Deploy into your project (auto: enable APIs → create bucket → grant IAM → deploy engine)
bash deploy.sh <PROJECT_ID>

# Deploy and register into Gemini Enterprise
bash deploy.sh <PROJECT_ID> --ge <GE_APP_ID>

# Update an existing engine in place (no GE re-registration needed)
bash deploy.sh <PROJECT_ID> --engine-id <ENGINE_ID>
```

Open the printed Playground link to chat. Resource details are in `setup.sh` — the artifact bucket needs **write** for the Agent Engine runtime SA and **read** for the Gemini Enterprise SA; the script grants both automatically.

### 💻 Local quick start (no deploy)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # set GOOGLE_CLOUD_PROJECT / GCS_BUCKET
gcloud auth application-default login

python run_local.py main.jpg                          # single image, fully automatic
python run_local.py main.jpg back_view.png marked.png # multi-image (roles auto-classified)
adk web ..                                            # visual multi-turn debugging
```

Zero-cost dry run (no GCP, LLM/image-gen mocked): `MOCK=1 python run_local.py main.jpg`

### 🧠 How it works

```
images ─▶ classify (main / global-ref / part closeup / user-marked)
            ▼
       decompose (main + refs → parts: name / description(3D topology) / bbox / symmetry)
            ▼  ┌──────── self-check loop (≤ MAX_ITERS) ────────┐
       annotate (PIL boxes) ─▶ critic (fix names/descriptions, find misses) ──not clean─┘
            ▼ clean
       multi-turn editing (rename/delete/merge/split/edit-desc, HITL state machine)
            ▼
       four_view × N (concurrency-limited, streamed one by one):
         part crop (scale anchor) + full image (style anchor) + back refs + closeups → Nano Banana Pro
            ▼
       parts.json + annotated image + four-view sheets (GCS)
```

- **Architecture**: ADK 2.0 dynamic workflow — a single `pipeline` node on the graph; sub-nodes are dispatched dynamically with `ctx.run_node` driven by a session-state machine (same pattern as the official `workflows/dynamic_nodes` sample);
- **bbox-driven**: coordinates come from the text model; annotation is deterministic PIL drawing (accurate & free); the same boxes anchor four-view cropping;
- **Image is the ground truth**: four-view prompts state that text descriptions are auxiliary — on conflict the image wins; text only supplements invisible surfaces;
- **Streaming**: each finished four-view sheet is pushed as an independent event (incremental streaming), immune to single-response size limits;
- **Images by reference**: generated images live in GCS; events carry gs:// references and download links, keeping responses lightweight.

---

<a id="中文"></a>
## 中文

面向 3D 建模/美术团队:上传角色原画,Agent 自动把它拆成可独立建模的部件清单(带边界框与左右对称标记),画出标注图供你确认修改,最后为每个部件生成**正交四视图**(前/后/左/右)——全程多轮对话即可完成,支持部署到 Vertex AI Agent Engine 并注册进 **Gemini Enterprise** 直接使用。

基于 **Google ADK 2.0 动态工作流** + **Nano Banana Pro(gemini-3-pro-image)** 构建。

### ✨ 你能得到什么

- **一句话拆图**:上传概念图 → 自动拆出部件清单(P1 头部、P2 肩甲…),每件含中文名称、可建模描述(含"环绕一圈/延伸后背"等 3D 走向)、bbox 坐标、对称标记;
- **标注图确认**:PIL 精确画框的标注图,支持对话式修改——改名/删除/合并/**拆分**(上传框选图拆出子件)/查看与修改描述;
- **四视图逐张流式生成**:说"全部"后每个部件的四视图一张张实时出现;不满意说"P5 重出,比例压扁了"即可带要求重做;
- **背面画得准**:附一张背面/其他角度参考图,拆解、自检、四视图全流程都会用它补主图看不到的背面;
- **模型思考可见**:拆解与自检阶段,模型的推理过程以思考样式流式展示;
- **产物齐全**:`parts.json`(结构化清单)+ 标注图 + 全部四视图,存 GCS 可直接下载。

### 🗣️ 使用流程(在 Gemini Enterprise 里)

```
🧑 上传角色概念图(可附背面/其他角度参考图)
🤖 判定各图角色,请你确认
🧑 「确认」                    → 🤖 自动拆件 + 自检,回【标注图 + 部件清单】
🧑 编辑清单(可反复):改名/删/合并/拆分/看描述/改描述
🧑 「确认」→「全部」或「P1,P4」  → 🤖 四视图一张张实时生成
🧑 「P5 重出,去掉多余裙边」(可反复) / 「结束」
🤖 完成 ✅ parts.json + 标注图 + 全部四视图
```

### 🚀 一键部署

**前置条件**:启用 Billing 的 GCP 项目;`gcloud` 已登录并配好 ADC(`gcloud auth login && gcloud auth application-default login`);Python ≥ 3.11。无需任何 API Key。

```bash
# 部署到你的项目(自动:开 API → 建桶 → 授权 → 部署 Agent Engine)
bash deploy.sh <PROJECT_ID>

# 部署并注册到 Gemini Enterprise
bash deploy.sh <PROJECT_ID> --ge <GE_APP_ID>

# 更新已部署引擎(原地更新,GE 无需重新注册)
bash deploy.sh <PROJECT_ID> --engine-id <ENGINE_ID>
```

部署完成后打开输出的 Playground 链接即可对话;GCP 资源细节见 `setup.sh`(artifact 桶需
Agent Engine 运行时 SA **写** + Gemini Enterprise SA **读**,脚本已自动双授权)。

### 💻 本地快速开始(不部署)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # 填 GOOGLE_CLOUD_PROJECT / GCS_BUCKET
gcloud auth application-default login

python run_local.py main.jpg                          # 单图一次性全自动
python run_local.py main.jpg back_view.png marked.png # 多图(角色自动判定)
adk web ..                                            # 可视化多轮调试
```

零成本试跑(不连 GCP,LLM/生图全 mock):`MOCK=1 python run_local.py main.jpg`

### 🧠 工作原理

```
多图 ─▶ classify(判定 主图/全局参考/部件特写/用户标注)
          ▼
     decompose(主图+参考 → 部件清单: 名称/描述(含3D走向)/bbox/对称)
          ▼  ┌────────── 自检循环 (≤ MAX_ITERS) ──────────┐
     annotate(PIL 画框) ─▶ critic(校名/修描述/补漏) ──未通过─┘
          ▼ 通过
     多轮对话编辑(改名/删/合并/拆分/改描述, HITL 状态机)
          ▼
     four_view × N(限并发,逐张流式):
       裁切图(比例锚) + 主图(风格锚) + 背面参考 + 部件特写 → Nano Banana Pro
          ▼
     parts.json + 标注图 + 四视图(GCS)
```

- **架构**:ADK 2.0 动态工作流——图上只有一个 `pipeline` 节点,内部用 `ctx.run_node` 按会话状态机动态调度各子节点(官方 `workflows/dynamic_nodes` 同款模式);
- **bbox 驱动**:坐标由文本模型产出,标注用 PIL 确定性画框(准、免费),同一坐标再用于四视图裁切比例锚点;
- **以图为准**:四视图提示词明确"文字描述是辅助,与图冲突以图为准;描述只补充图上看不到的背面";
- **流式**:四视图每完成一张即以独立事件推送(增量流式),不受单响应体积限制;
- **图片走引用**:生成图存 GCS,事件里只带 gs:// 引用与下载链接,响应轻量。

### 📁 目录 / Directory

```
├── deploy.sh / setup.sh   # 一键部署 / GCP 资源与授权(幂等) · one-command deploy / idempotent GCP setup
├── decompose_agent/       # Agent 本体 · the agent
│   ├── agent.py           #   root_agent = Workflow([(START, pipeline)])
│   ├── nodes.py           #   全部节点 + 多轮状态机 · all nodes + HITL state machine
│   ├── prompts.py         #   提示词 · prompts
│   ├── draw.py / gemini.py / schemas.py / plugins.py / mock.py / config.py
│   └── requirements.txt   #   运行时依赖(部署打包) · runtime deps (packaged on deploy)
├── run_local.py           # 本地命令行入口 · local CLI entry
└── pyproject.toml
```

### ⚙️ 常用环境变量 / Key env vars

| 变量 Variable | 作用 Purpose | 默认 Default |
|---|---|---|
| `TEXT_MODEL` / `IMAGE_MODEL` | 文本/生图模型 · text / image models | `gemini-3.5-flash` / `gemini-3-pro-image` |
| `AUTO_CONFIRM` | `0`=多轮对话(GE) · multi-turn;`1`=一次性全自动 · one-shot | 部署默认 `0` |
| `MAX_ITERS` | 标注↔自检循环上限 · self-check loop cap | `3` |
| `FOURVIEW_CONCURRENCY` | 四视图并发 · four-view concurrency | `4` |
| `SKIP_FOURVIEW=1` | 只拆解不出图(省钱)· decompose only | 关 off |
| `MOCK=1` | 离线零成本验证 · offline mock | 关 off |

> ⚠️ 模型 location 固定走 `global`(Nano Banana Pro 仅 global 提供),与部署 region 自动解耦。
> Model location is pinned to `global` (required by Nano Banana Pro), decoupled from the deploy region.
