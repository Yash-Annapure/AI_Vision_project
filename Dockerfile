# One-command start: `docker compose up`, then open http://localhost:8000 (README). CPU PyTorch by default; with an
# NVIDIA GPU, docker-compose.gpu.yml builds it with CUDA PyTorch instead and the app uses the GPU.

# 1) the page: the React app, built with Node
FROM node:22-slim AS page
WORKDIR /page
COPY app/frontend/package.json app/frontend/package-lock.json ./
RUN npm ci
COPY app/frontend/ ./
RUN npm run build

# 2) the server: Python with PyTorch, the app, and the experiment code it wraps (the app runs what was evaluated)
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
ENV PIP_NO_CACHE_DIR=1 SAM2_BUILD_CUDA=0 PYTHONUNBUFFERED=1
WORKDIR /app
COPY app/requirements.txt app/requirements.txt
# which PyTorch: CPU by default; docker-compose.gpu.yml passes the CUDA 13.2 pair (torchvision 0.29 is built for torch 2.14)
ARG TORCH="torch==2.15.0+cpu torchvision==0.29.2+cpu"
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
# torch first, then the rest without build isolation: sam2's build imports torch and would otherwise fetch its own
RUN pip install setuptools wheel \
 && pip install $TORCH --index-url $TORCH_INDEX \
 && pip install --no-build-isolation -r app/requirements.txt
COPY experiments/ experiments/
COPY app/backend/ app/backend/
COPY app/sample/ app/sample/
COPY --from=page /page/dist app/frontend/dist
WORKDIR /app/app/backend
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
