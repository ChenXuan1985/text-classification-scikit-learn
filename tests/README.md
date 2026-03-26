# 测试说明

本项目使用 pytest 作为测试框架，为文本分类项目提供完整的测试覆盖。

## 测试文件结构

```
tests/
├── __init__.py           # 测试包初始化
├── conftest.py           # pytest 配置和共享 fixtures
├── test_data.py          # 数据准备和读取逻辑测试
├── test_train.py         # 训练流程测试
├── test_predict.py       # 预测逻辑测试
├── test_integration.py   # 集成测试和端到端测试
└── README.md             # 本说明文件
```

## 测试覆盖范围

### 1. 数据准备/读取逻辑 (`test_data.py`)
- `get_languages_from_file()` 函数的各种输入场景
- 文件不存在时的错误处理
- 多种分隔符和空白字符处理
- 真实语言文件读取验证

### 2. 训练流程 (`test_train.py`)
- `no_number_preprocessor()` - 数字预处理
- `DataModel` 类功能
- `prepare()` - 数据准备和加载
- `stratify_split_train_test()` - 数据分割
- `create_model()` - 模型创建
- `train()` - 模型训练
- `save_model()` - 模型保存
- `evaluate_test_set()` - 模型评估

### 3. 预测逻辑 (`test_predict.py`)
- `load_model()` - 模型加载
- `predict()` - 预测功能（使用 mock 输入）
- 模型保存/加载一致性验证

### 4. 集成测试 (`test_integration.py`)
- 端到端完整工作流测试
- 错误处理场景
- 配置参数测试
- 数据质量测试
- Unicode 和多语言支持

## 运行测试

### 安装测试依赖

```bash
# 安装项目依赖
pip install -r requirements.txt

# 安装 pytest
pip install pytest
```

### 运行所有测试

```bash
# 从项目根目录运行
python -m pytest tests/

# 或简写
pytest
```

### 运行特定测试文件

```bash
# 只运行数据相关测试
pytest tests/test_data.py

# 只运行训练相关测试
pytest tests/test_train.py

# 只运行预测相关测试
pytest tests/test_predict.py

# 只运行集成测试
pytest tests/test_integration.py
```

### 运行特定测试类或方法

```bash
# 运行特定测试类
pytest tests/test_data.py::TestGetLanguagesFromFile

# 运行特定测试方法
pytest tests/test_train.py::TestNoNumberPreprocessor::test_removes_digits
```

### 查看详细输出

```bash
# 显示详细输出
pytest -v

# 显示打印内容
pytest -v -s

# 显示测试覆盖率（需要安装 pytest-cov）
pip install pytest-cov
pytest --cov=lib --cov-report=term-missing
```

### 调试模式

```bash
# 遇到第一个错误就停止
pytest -x

# 进入 PDB 调试模式
pytest --pdb
```

## 测试设计原则

1. **独立性**：每个测试独立运行，不依赖其他测试的状态
2. **可重复性**：测试使用临时目录和文件，可重复运行
3. **无网络依赖**：所有测试不依赖真实网络请求
4. **快速执行**：测试设计为轻量级，在 CPU 上快速完成
5. **清晰组织**：按功能模块组织测试，便于维护

## 注意事项

- 测试使用 `tempfile` 创建临时目录，测试结束后自动清理
- 预测测试使用 `unittest.mock.patch` 模拟用户输入
- 模型测试使用最小数据集以确保快速执行
- 所有测试可在本地 CPU 环境直接运行，无需 GPU
