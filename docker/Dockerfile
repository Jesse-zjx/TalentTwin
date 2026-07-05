# TalentTwin —— KDD Cup 2026 Creative Track 可复现镜像
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY . /app
ENV AI_INTERVIEWER_MODE=mock \
    REPO_ROOT=/app \
    HOST=0.0.0.0 \
    PORT=8080 \
    PYTHONIOENCODING=utf-8

EXPOSE 8080
# 默认起 Web 看板(mock 模式零网络即可演示,内置策展好的候选人数据);
# 接真实模型:docker run -e AI_INTERVIEWER_MODE=deepseek -e LLM_BASE_URL=... -e LLM_MODEL=... -e LLM_API_KEY=... ...
CMD ["python", "scripts/run_server.py"]
