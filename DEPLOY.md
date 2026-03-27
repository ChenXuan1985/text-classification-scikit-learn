# 部署与运行指南

本文档说明如何使用 Docker 容器化运行文本语言分类项目。

## 快速开始

### 前置要求

- Docker 20.10+
- Make (可选，用于简化命令)

### 最小验证命令

```bash
# 1. 构建镜像
docker build -t text-classification-sklearn:latest .

# 2. 运行 smoke test
docker run --rm text-classification-sklearn:latest test

# 3. 查看帮助
docker run --rm text-classification-sklearn:latest --help
```

## 完整工作流程

### 方式一：使用 Makefile

```bash
# 构建镜像
make build

# 下载数据 (需要网络访问 Wikipedia)
make download

# 训练模型 (model.pkl 保存在当前目录)
make train

# 预测 (交互式)
make predict

# 运行测试
make test
```

### 方式二：直接使用 Docker

```bash
# 构建镜像
docker build -t text-classification-sklearn:latest .

# 下载数据
docker run --rm -v $(pwd)/data:/app/data text-classification-sklearn:latest \
    download --out /app/data --samples 100

# 训练模型 (model.pkl 保存在当前目录)
docker run --rm \
    -v $(pwd)/data:/app/data \
    -v $(pwd)/model.pkl:/app/model.pkl \
    text-classification-sklearn:latest train --data /app/data

# 预测 (交互式)
docker run -it --rm -v $(pwd)/model.pkl:/app/model.pkl text-classification-sklearn:latest predict

# 运行测试
docker run --rm text-classification-sklearn:latest test
```

### 方式三：使用 Docker Compose

```bash
# 构建镜像
docker-compose build

# 下载数据
docker-compose --profile data run download

# 训练模型
docker-compose --profile train run train

# 预测 (交互式)
docker-compose --profile predict run predict

# 运行测试
docker-compose --profile test run test
```

## 目录挂载说明

| 容器路径 | 主机路径 | 说明 |
|---------|---------|------|
| `/app/data` | `./data` | 训练数据目录 |
| `/app/model.pkl` | `./model.pkl` | 模型文件 (训练输出/预测输入) |

**注意**: 不要挂载整个 `/app` 目录，否则会覆盖容器内的入口脚本和代码文件。

## 可用命令

| 命令 | 说明 | 参数 |
|-----|------|-----|
| `download` | 从 Wikipedia 下载训练数据 | `--out`, `--samples`, `--file` |
| `train` | 训练语言分类模型 | `--data` |
| `predict` | 使用模型预测语言 (交互式) | 无 |
| `test` | 运行 smoke test | 无 |
| `--help` | 显示帮助信息 | 无 |

## 输出文件

训练完成后，模型文件保存在当前目录：

```
model.pkl
```

## 本地运行 (无 Docker)

```bash
# 安装依赖
pip install -r requirements.txt

# 下载数据
python lib/data.py --out data --samples 100

# 训练模型
python lib/train.py --data data

# 预测
python lib/predict.py
```

## CI/CD 集成

项目包含 GitHub Actions CI 配置 (`.github/workflows/ci.yml`)，自动执行：

1. **Lint 检查**: 使用 Ruff 进行代码检查
2. **镜像构建**: 验证 Docker 镜像可正常构建
3. **Smoke Test**: 验证导入和最小训练流程
4. **Docker Test**: 在容器中运行 smoke test

## 常见问题

### Q: 下载超时怎么办？

A: Wikipedia API 可能有访问限制，可以：
- 减少 `--samples` 数量
- 使用代理
- 手动准备数据文件

### Q: 训练需要多少数据？

A: 最小测试可用 3-5 个样本/语言，生产建议 100+ 样本/语言。

### Q: 如何使用自定义数据？

A: 将数据文件放入 `data/<语言代码>/` 目录，格式为每行一个文本样本。

## 验证清单

- [ ] Docker 镜像构建成功
- [ ] Smoke test 通过
- [ ] 训练流程完成并生成 `model.pkl`
- [ ] 预测功能正常工作
