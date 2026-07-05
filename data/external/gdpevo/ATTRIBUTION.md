# GDPevo 数据来源与许可 (Attribution)

## 来源 (Source)
- 项目:**GDPevo** — 企业级 Agent 自进化基准 (Generalist Digital-workforce Progressive evolution)
- 仓库:https://github.com/Prism-Shadow/GDPevo (branch `main`)
- 抓取日期:2026-07-03

## 许可 (License)
- **Apache License 2.0**(全文见同目录 `LICENSE`)。
- Apache-2.0 允许在保留版权与许可声明、标注修改的前提下用于商业/非商业的使用、复制、修改与再分发。

## 我们如何使用 (How we use it) —— 真实执行,非仅叙事
与"仅提炼业务语义作叙事"不同,本仓把 GDPevo 任务接入为**第 4 个真实执行数据源**
(与 Job-Bench 代码执行、SOP-Bench 工具决策并列):
- 数字分身(LLM)读取任务的**真实企业业务数据**(`env/data/*.json`,作为 Python 变量注入
  `tools/code_exec.py` 隔离子进程),**真写 Python 求解**,产出与 `answer_template.json`
  同构的结构化 JSON 答案(赋给 `RESULT`)。
- 用 GDPevo **上游自带的评测器**(`train_tasks/<id>/eval/eval.sh` → `evaluate.py`,按 rubric
  加权)对答案打分,得到**客观、加权 rubric 正确率**作为沙盒 overall;判分确定性、独立于面试分。
- 执行出错/答案不合规时,把报错回喂让分身自纠一次(呼应"感知→计划→执行→验证→自纠"内核)。

## 本目录保存的原始文件 (Retained raw files)
仅保留本系统实际执行/评分所需的最小子集,保持上游相对目录结构以便 `eval.sh` 正确定位标准答案:
- `task_group_001/` — CRM · HarborCRM 会后线索交接审计(env/data + train_001 的 input/output/eval)。
- `task_group_005/` — ERP · Northwind 报销到应付(AP)关账复核(env/data + train_001 的 input/output/eval)。
- `LICENSE` — 上游 Apache-2.0 许可全文。

## 修改声明 (Modifications)
- 原任务提示假设通过 mock API(`env/server.py`)访问数据;我们不运行该 mock 服务,改为把
  `env/data/*.json` 直接作为只读 Python 变量注入沙盒,业务语义等价。评测器 `evaluate.py` 未改动。
- 未再分发完整数据集(仅上述最小子集)。
