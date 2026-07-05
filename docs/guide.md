# 复现指南(Reproducibility Guide) · TalentTwin · Team 1474

对应 KDD 4.3:setup、依赖、运行步骤、预期输出。两种复现路径:**本地 Python** 或 **Docker**。

## 1. 环境
- Python 3.10+。OS:Windows / Linux / macOS 均可。
- `mock` 模式**零网络**;接真实模型时配 `LLM_BASE_URL / LLM_MODEL / LLM_API_KEY`(任意 OpenAI 兼容端点)。

## 2. 安装
```bash
cd ai-interviewer
pip install -r requirements.txt
cp .env.example .env        # mock 可不改;接真实模型则填 LLM_*
```
依赖:fastapi, uvicorn, openai, pandas, numpy, scipy, pydantic, pytest(完整见 `DISCLOSURE.md`)。

## 3. 运行与预期输出

### 3.1 CLI 端到端(mock,零网络)
```bash
python scripts/run_demo.py
```
预期:打印三位候选人的 Markdown 报告——
- **c01 李明**:决策 **advance**,无关键风险;
- **c02 王强**:● `rag_consistency` critical(简历↔回答矛盾)+ **需人工复核**;
- **c03 张伟**:决策 **reject**;
- 跨岗位比较、HR 面文化匹配度、四五规则公平性、数据驱动阈值 **70.2**(交叉核验一致);
- 末尾 baseline/消融对照表。

### 3.2 评测证据
```bash
AI_INTERVIEWER_MODE=mock python scripts/run_eval.py
```
预期:造假检出 **完整=检出✓ / 消融=漏检✗ / 朴素 baseline=漏检✗(且把 c02 判 advance 满分)**;多变体对抗 2/3;40 人群体公平性/异常分析。详见 `docs/evaluation.md`。

### 3.3 Web 看板 + 简历流转
```bash
python -m uvicorn src.web.server:app --host 0.0.0.0 --port 8080
```
预期:招聘方工作台 `http://localhost:8080`(演示账号 `hr / hr123`),看板含 18 位候选人按阶段分列;点卡片看证据/核验/沙盒/Agent 轨迹;候选人门户 `/apply` 可与 AI 面试官实时对话。看板右上「↺ 重置到基线版本」可一键还原演示数据。

### 3.4 测试
```bash
python -m pytest -q
```
预期:**103 项全部通过**(覆盖沙盒安全 / 数据分析交叉核验 / 评分与核验 / 造假检出 / 工作流 / 检索 / 持久化 / 实操沙盒 / 多岗位 / Web 端点)。

### 3.5 真实模型(可选)
```bash
AI_INTERVIEWER_MODE=deepseek python scripts/run_demo.py   # 需先在 .env 配置 LLM_*
```
预期:真实 LLM 调用;打分证据从转写原文摘取;校准与参考不一致时自动回退(日志可见)。

### 3.6 能力 × 成本评测(可选,需真实模型 + 数据集)
```bash
AI_INTERVIEWER_MODE=deepseek SANDBOX_METHOD=real_data python scripts/run_sandbox_eval.py
```
预期:对比强模型与便宜小模型的客观 TSR 与成本——本批有界数值任务两者均达高 TSR(便宜模型即够用,呼应 7.5);判分独立于面试分,一致性 flag 在客观分偏低时抓"注水者";产物写入 `results/`。数据集缺失或 mock 模式会打印指引并跳过(不伪造数字)。数据集来源见 `DISCLOSURE.md`。

## 4. Docker
```bash
docker build -f docker/Dockerfile -t creative_team1474:v1 .
docker run -p 8080:8080 creative_team1474:v1               # 默认起 Web(8080)
docker run creative_team1474:v1 python scripts/run_demo.py # 跑 CLI 演示
# 导出镜像存档(提交用):
docker save creative_team1474:v1 | gzip > creative_team1474_v1.tar.gz
```

## 5. 配置开关(消融/参数)
见 `.env.example`:`ENABLE_CONSISTENCY / ENABLE_SANDBOX / ENABLE_ADAPTIVE / ENABLE_HR_SCREEN` 等可隔离各模块复现消融;`MATCH_GATE_THRESHOLD / INTERVIEW_MAX_TURNS / SANDBOX_RUNS` 调参。

## 6. 校验关键论断的最小命令
- 「造假检出 完整 vs 消融/baseline」:`AI_INTERVIEWER_MODE=mock python scripts/run_eval.py`
- 「execute_python 与参考交叉核验一致」:`python scripts/run_demo.py` 看 `工具核验:一致 ✓`
- 「沙盒越权被拦截」:`python -m pytest -q tests/test_security.py`
