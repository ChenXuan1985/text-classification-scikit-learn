# 部署与运行指南

本文档说明如何使用 Docker 运行文本分类项目。

## 前置要求

- Docker Engine 20.10+
- Docker Compose 2.0+ (可选)

## 快速开始

### 1. 构建镜像

```bash
docker build -t text-classification-sklearn:latest .
```

### 2. 下载训练数据

```bash
# Docker
docker run --rm -v $(pwd)/data:/app/data text-classification-sklearn:latest \
  python lib/data.py --out data --file iso-639-1.csv --samples 50

# Docker Compose
docker compose run --rm download
```

### 3. 训练模型

```bash
# Docker
docker run --rm \
  -v $(pwd)/data:/app/data \
  -v $(pwd):/app \
  text-classification-sklearn:latest \
  python lib/train.py --data data

# Docker Compose
docker compose run --rm train
```

训练完成后，`model.pkl` 生成在当前目录。

### 4. 运行预测

```bash
# Docker (交互式)
docker run --rm -it \
  -v $(pwd):/app:ro \
  text-classification-sklearn:latest \
  python lib/predict.py

# Docker Compose
docker compose run --rm predict
```

## 验证

```bash
# 冒烟测试
mkdir -p data/en data/de
echo "English sample." > data/en/test.txt
echo "Deutscher Text." > data/de/test.txt

docker run --rm \
  -v $(pwd)/data:/app/data \
  -v $(pwd):/app \
  text-classification-sklearn:latest \
  python lib/train.py --data data

ls model.pkl && echo "✓ 成功"
```

## 文件说明

| 文件 | 用途 |
|------|------|
| `Dockerfile` | 镜像构建定义 |
| `.dockerignore` | 排除开发/生成的文件 |
| `docker-compose.yml` | 本地编排配置 |
| `.github/workflows/ci.yml` | GitHub Actions CI |
| `Makefile` | 便捷命令 (可选) |

## CI 流程

推送到 main/master 分支或提交 PR 时自动触发：
1. Python lint 检查
2. Docker 镜像构建
3. 冒烟测试 (mock 数据训练 + 预测)
