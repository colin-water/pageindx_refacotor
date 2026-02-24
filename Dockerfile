FROM python:3.11-slim

WORKDIR /app

# 1. 先拷贝 requirements.txt
COPY requirements.txt .

# 2. 安装官方依赖 + FastAPI 相关库
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install fastapi uvicorn python-multipart openai requests

# 3. 拷贝剩下的所有代码（.dockerignore 会自动过滤掉无用文件）
COPY . .

# 4. 暴露端口并启动你写的 wrapper
EXPOSE 8001
CMD ["python", "api_wrapper.py"]