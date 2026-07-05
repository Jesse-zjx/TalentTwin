# TalentTwin — 数字分身招聘智能体

> **KDD Cup 2026 · Data Agents for Complex Data Analysis · Creative Track · Team 1474**

**TalentTwin** 是一个把「复杂招聘数据分析」作为核心能力的 **Data Agent**：面对多源、含噪、信息不完整的候选人数据，它自主完成 **感知 → 规划 → 工具执行 → 验证 → 自纠** 的闭环，产出**可解释、可追溯、可复现**的录用建议。核心亮点是**数字分身沙盒**——把候选人能力画像克隆成数字分身，在系统内真实地把岗位业务做一遍。AI 负责规模化、客观化的评估，**人做最终决策**。

它不是「把简历喂给大模型打个分」，而是一条可观测的评估链路：

- 🧩 **双画像匹配初筛** — 简历画像 × 岗位画像的语义匹配门控，不达标不进入昂贵的深度评估
- 🗣 **自适应 AI 面试** — 多轮诱导式对话，顺着回答逐层追问；末环由 **AI 同事**加入做协作演练
- 🔬 **证据化五维评分 + 核验自纠** — 每个维度分都引用面试原话并核验是否「接地」，对夸大/脚本化作答交叉核验
- 🧪 **数字分身实操沙盒** — 把候选人能力画像克隆成数字分身，在系统内真实地把岗位业务做一遍（写代码 → 隔离执行 → 对标准答案客观判分，含报错自纠）
- 📊 **群体数据洞察** — 数据驱动通过线标定、公平性（四五规则）、分群与驱动因素，全部由 Agent 在沙盒里实跑代码并交叉核验

---

## 🚀 Quick Start

### 环境要求

- Python 3.10+
- 一个 OpenAI 兼容的 LLM 端点（`LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY`）；**可选** —— 不配也能以 `mock` 模式零网络运行
- 可选：Docker

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境

```bash
cp .env.example .env
```

打开 `.env`，按需设置运行模式与 LLM 端点：

```bash
AI_INTERVIEWER_MODE=deepseek        # mock(零网络,启发式) | deepseek(接真实 OpenAI 兼容端点)
LLM_BASE_URL=https://your-endpoint/v1
LLM_MODEL=your-model
LLM_API_KEY=your-key
```

> 系统自带一套**预生成的演示数据**（`data/demo_state.json`）。看板、候选人详情、群体洞察、以及 HR 端「运行 AI 评估」的回放**无需任何大模型即可展示**；只有「候选人现场发起全新 AI 面试」才需要真实 LLM。

### 3. 启动服务

```bash
python -m uvicorn src.web.server:app --host 0.0.0.0 --port 8080
```

打开 **招聘方工作台**：`http://localhost:8080`（演示账号 `hr / hr123`）
打开 **候选人投递门户**：`http://localhost:8080/apply`

### 4. Docker（可选）

```bash
docker build -f docker/Dockerfile -t talenttwin . && docker run -p 8080:8080 talenttwin
```

---

## 💡 端到端走一遍

**候选人视角**（`/apply`）
1. 收到投递链接 → 选择岗位、填写/上传简历 → 提交
2. 系统即时语义初筛；通过后进入 AI 面试
3. 与 AI 面试官自适应多轮对话；末环 AI 同事加入协作演练
4. 面试结束获得脱敏反馈；最终结果由 HR 复核后邮件通知

**招聘方视角**（工作台）
1. **发起招聘需求** — 填岗位/JD/编制，可自定义岗位特定评估维度（Rubric）
2. **运行 AI 评估** — 一键触发：交互面试 → 五维评分 + 证据抽取 → 核验自纠 → 生成报告 → 数字分身沙盒，全过程可展开查看
3. **人工复试** — 招聘方结合 AI 报告（维度证据 / 沙盒表现 / 建议追问）进一步面试
4. **会签决策** — HR 提议、用人部门会签终签，全程留痕
5. **群体数据洞察 / 导出** — 分群、公平性、驱动因素分析；导出简历与评估报告

> 看板右上角的 **「↺ 重置到基线版本」** 可一键把所有候选人恢复到预设状态，便于反复演示 / 测试。

---

## 🏗 How It Works

一条可追溯的评估流水线，配合真实招聘工作流（ATS）：

| 阶段 | 模块 | 职责 |
|---|---|---|
| ① 画像生成 | `pipeline/profiling` | 简历 + JD → 候选人画像 / 岗位画像（含隐性特质，带证据） |
| ② 匹配初筛 | `pipeline/matching` | 双画像语义匹配 + 硬需求覆盖率 → **门控**（不达标不进入深度评估，省成本） |
| ③ 交互面试 | `pipeline/planner` · `interviewer` · `adaptive` | 出题规划 + 多轮诱导面试 + AI 同事协作演练 + 逐轮自适应 replan |
| ④ 评分核验 | `pipeline/scorer` · `verifier` · `reporter` | 证据化多维打分（AHP 加权）+ 四类核验（证据接地 / 代答守卫 / 简历↔回答一致性 / 置信门控）+ 可解释报告 |
| ⑤ 数字分身沙盒 | `sandbox/` | 由能力画像建分身 → 真实业务任务实操（真写 Python → 隔离执行 → 对标准答案判分，含自纠）→ 与面试分做一致性交叉校验 |
| ⑥ 群体洞察 | `pipeline/analytics` · `data_analyst` | 数据驱动通过线标定 + z-score 排名 + 四五规则公平性 + 分群 / 驱动因素（execute_python 实跑 + 交叉核验） |
| ATS 工作流 | `recruitment/workflow` | 角色权限（HR / 用人部门 / 面试官）· 简历流转 · 转交 / 评论 / 两段会签 |

**多岗位适配**：`src/roles.py` 内置数据工程 / 会计审计 / 生物统计 / 合规风控 / CRM / ERP 等岗位，同一套评估 Agent 无需改代码即可切换，并各自绑定对应的实操沙盒。

**LLM 与可复现**：走任意 OpenAI 兼容端点（`.env` 配置）；`mock` 模式零网络；所有 LLM 调用都有确定性回退分支，失败自动降级并显式标注（绝不伪造结果）。

---

## 📊 Evidence

以下关键结果均可复现:`AI_INTERVIEWER_MODE=mock python scripts/run_eval.py`（确定性、零网络）。

**① 消融实验（Ablation）** — 对造假候选人（简历正常但面试夸大资历）逐一关闭组件：

| 配置 | 造假候选人处置 | 检出 |
|---|---|---|
| **完整系统** | reject + 转人工复核 | ✅ |
| 关闭一致性核验 | reject（不再标记复核） | ❌ 漏检 |
| 朴素 baseline（无核验，只看流利度） | **advance（100 分）** | ❌ 被骗 |

抓造假的关键组件是 **RAG「简历 ↔ 面试回答」一致性核验**；朴素 baseline 会把造假者直接打成满分通过。

**② 对抗测试（Adversarial）** — 多变体造假 **2/3 检出**：报数字的夸大（`fab_numeric`）与空泛吹嘘（`fab_vague`）被抓；简历自洽的软造假（`fab_consistent`）是当前边界（诚实标注，不伪装成 1.0）。

**③ 成本与延迟（Cost & Latency）** — 每次完整评估平均 **≈32 次 LLM 调用 / ≈10.3 万 tokens**（后端 DeepSeek 兼容端点）。**成本分层**:出题/提问/模拟走便宜的 policy 端点,仅打分与核验走强 judge 端点;`mock` 模式 0 网络调用、确定性复现。

**④ 校准与公平** — 数据驱动通过线 = **70.2**（历史样本 n=**80**，评分效度 r=**0.739**，Youden's J≈0.76），由 `execute_python` 实跑并与确定性参考交叉核验一致；四五规则公平性自动审计，检出组间不利影响。

覆盖 **103** 项 pytest（评分 / 核验 / 沙盒 / 实操代码执行 / 多岗位 / 公平性 / Web 端点等离线用例）。

> 详细评测材料（含完整消融矩阵、多变体明细、逐候选人成本表）见 [`docs/evaluation.md`](docs/evaluation.md)。

---

## 🗂 Repository Layout

| 路径 | 说明 |
|---|---|
| [`src/pipeline`](src/pipeline) | 画像 / 匹配 / 出题 / 面试 / 自适应 / 评分 / 核验 / 报告 / 数据分析 / 群体洞察 |
| [`src/sandbox`](src/sandbox) | 数字分身沙盒:实操任务、代码执行判分、一致性校验 |
| [`src/tools`](src/tools) | `code_exec`（execute_python 隔离沙盒）/ retrieval（RAG）/ docparse |
| [`src/domains`](src/domains) | 胜任力模型:通用五维框架 / HR 文化面 |
| [`src/recruitment`](src/recruitment) | 招聘工作流 / 简历流转（ATS） |
| [`src/web`](src/web) | FastAPI 服务 + 招聘方工作台 + 候选人门户（静态前端） |
| [`src/eval`](src/eval) | baseline / 消融 / 失败案例评测 |
| [`data`](data) | JD、示例简历、历史录用表、演示数据与基线 |
| [`scripts`](scripts) | 运行 / 评测 / 数据生成脚本 |
| [`tests`](tests) | pytest 用例 |

---

## 🛠 Development

```bash
# 运行测试
python -m pytest -q

# CLI 端到端演示（mock,零网络）
python scripts/run_demo.py

# 评测（baseline + 消融 + 失败案例）
python scripts/run_eval.py
```

---

## ⚠️ Known Limitations

- **模型依赖与延迟**：一次完整评估包含多轮 LLM 调用与沙盒执行，可能耗时数分钟；大模型偶发抖动会触发降级回退。
- **沙盒覆盖**：部分岗位为真实实操沙盒（数据 / 会计类），尚未配置实操环境的岗位以数字分身画像模拟适配度，客观性稍弱。
- **评分波动**：LLM 评分存在一定波动，因此系统保留人工复核与人工纠正维度分的闭环——AI 辅助，不替代人。
- **多模态**：候选人语音作答为预留接口（未接 ASR），当前以文本为主。
- **公平性 / 效度**：指标基于当前样本量，规模化后需持续校准。

---

## 📄 License & Disclosure

本项目以 [MIT License](LICENSE) 开源。数据来源、合成方式与合规说明见 [DISCLOSURE.md](DISCLOSURE.md)。
