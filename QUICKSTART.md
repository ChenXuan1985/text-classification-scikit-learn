# 快速开始指南

## 项目简介

这是一个基于 scikit-learn 的文本分类（语言检测）迷你训练项目，是原始示例脚本的增强版。

**新增功能：**
- ✅ 可配置的训练参数（向量化方式、分类器选择、测试集比例等）
- ✅ 完整的评估输出（交叉验证结果、混淆矩阵、分类报告）
- ✅ 结果本地保存（模型文件、指标摘要、配置、报告）
- ✅ 多种预测模式（单文本、批量文件、交互模式）

---

## 快速开始

### 1. 环境准备

```bash
# 安装依赖
pip install -r requirements.txt
```

### 2. 下载训练数据

```bash
# 从维基百科下载6种语言的训练样本（每语言50个样本）
python lib/data.py --out data --samples 50 --file iso-639-1.csv
```

### 3. 训练模型

**方式一：快速训练（默认参数）**
```bash
python run_training.py --quick
```

**方式二：自定义训练（交互配置）**
```bash
python run_training.py --custom
```

**方式三：高级命令行配置**
```bash
python -m lib.train_enhanced --test_size 0.3 --classifier_type ComplementNB --cv_folds 5
```

### 4. 查看训练结果

训练完成后，所有结果保存在 `results/` 目录：

```
results/
├── model.pkl              # 训练好的模型文件
├── metrics.json           # 评估指标（JSON格式）
├── config.json            # 训练配置
├── report.txt             # 完整评估报告
└── confusion_matrix.png   # 混淆矩阵可视化（如已安装matplotlib）
```

**查看报告示例：**
```bash
cat results/report.txt
```

### 5. 使用模型进行预测

**方式一：交互模式（推荐）**
```bash
python -m lib.predict_enhanced --interactive
```

**方式二：单文本预测**
```bash
python -m lib.predict_enhanced --text "Hello, world!"
python -m lib.predict_enhanced --text "你好，世界！"
```

**方式三：批量文件预测**
```bash
# 准备输入文件（每行一个文本）
echo "This is English" >> input.txt
echo "这是中文" >> input.txt

# 批量预测
python -m lib.predict_enhanced --file input.txt --output predictions.txt
```

---

## 完整命令示例

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 下载数据（每语言100个样本）
python lib/data.py --out data --samples 100 --file iso-639-1.csv

# 3. 训练（使用ComplementNB分类器，30%测试集）
python -m lib.train_enhanced --classifier_type ComplementNB --test_size 0.3

# 4. 查看结果
cat results/report.txt

# 5. 交互预测
python -m lib.predict_enhanced
```

---

## 可配置参数说明

**训练参数：**
- `--data_dir`: 数据目录（默认: `data`）
- `--test_size`: 测试集比例（默认: `0.4`）
- `--random_state`: 随机种子（默认: `42`）
- `--cv_folds`: 交叉验证折数（默认: `5`）
- `--classifier_type`: 分类器类型（`MultinomialNB` 或 `ComplementNB`）
- `--alpha`: 分类器平滑参数（默认: `1.0`）
- `--config`: 从JSON文件加载配置

**预测参数：**
- `--model`: 模型路径（默认: `results/model.pkl`）
- `--text`: 单文本输入
- `--file`: 批量输入文件
- `--output`: 预测结果输出文件
- `--top_n`: 显示前N个概率（默认: `3`）
- `--interactive`: 交互模式

---

## 目录结构

```
.
├── data/                    # 训练数据目录
│   ├── de/                 # 德语样本
│   ├── en/                 # 英语样本
│   ├── zh/                 # 中文样本
│   └── ...
├── lib/
│   ├── config.py           # 配置管理模块
│   ├── metrics.py          # 指标评估模块
│   ├── train_enhanced.py   # 增强版训练脚本
│   ├── predict_enhanced.py # 增强版预测脚本
│   ├── data.py             # 原始数据下载脚本（保留）
│   ├── train.py            # 原始训练脚本（保留）
│   └── predict.py          # 原始预测脚本（保留）
├── results/                # 训练输出目录
├── iso-639-1.csv           # 支持的语言列表
├── requirements.txt        # Python依赖
├── run_training.py         # 训练入口脚本
└── QUICKSTART.md           # 本文件
```

---

## 验证方法

运行以下命令验证项目是否正常工作：

```bash
# 验证训练
python -c "from lib.train_enhanced import train; from lib.config import get_default_config; print('Import OK')"

# 验证预测
python -c "from lib.predict_enhanced import load_model, predict_single; print('Import OK')"

# 快速验证完整流程（需先下载数据）
python run_training.py --quick
```
