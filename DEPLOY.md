# 部署说明

## 快速开始

```bash
# 1. 构建镜像
make build

# 2. 下载数据
make download

# 3. 训练模型
make train

# 4. 交互式预测
make predict
```

## 原生 Docker 命令

```bash
# 构建镜像
docker build -t text-classifier .

# 下载数据
mkdir -p data && touch model.pkl
docker run -v $(pwd)/data:/app/data text-classifier python lib/data.py --out data --samples 100

# 训练
docker run -v $(pwd)/data:/app/data -v $(pwd)/model.pkl:/app/model.pkl text-classifier python lib/train.py --data data

# 预测
docker run -it -v $(pwd)/model.pkl:/app/model.pkl text-classifier
```

## CI 流程

项目配置了 GitHub Actions CI，每次推送会自动：
- 构建 Docker 镜像
- 运行冒烟测试（验证依赖和核心功能）

## 文件结构

```
.
├── Dockerfile              # 镜像构建配置
├── .dockerignore          # Docker 忽略文件
├── docker-compose.yml     # Docker Compose 配置
├── .github/workflows/ci.yml # CI 配置
├── Makefile               # 常用命令封装
├── DEPLOY.md              # 本文档
├── lib/                   # 核心代码
├── data/                  # 训练数据
└── model.pkl              # 训练好的模型
```
