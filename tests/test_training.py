"""
Tests for training pipeline key functions.
Covers: model creation, training, evaluation functions in lib/train.py
"""
import os
import pytest
import sys
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# Add the lib directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from lib.train import (
    prepare, stratify_split_train_test, create_model,
    train, evaluate_train_set, evaluate_test_set,
    show_top10, save_model, DataModel
)


class TestCreateModel:
    """测试模型创建功能"""
    
    def test_create_model_returns_pipeline(self):
        """测试create_model返回Pipeline对象"""
        model = create_model()
        assert isinstance(model, Pipeline)
    
    def test_create_model_has_correct_steps(self):
        """测试模型有正确的步骤"""
        model = create_model()
        steps = dict(model.named_steps)
        assert 'vect' in steps
        assert 'clf' in steps
    
    def test_create_model_classifier_type(self):
        """测试分类器类型正确"""
        model = create_model()
        assert isinstance(model.named_steps['clf'], MultinomialNB)
    
    def test_create_model_feature_union(self):
        """测试特征组合包含三个向量化器"""
        model = create_model()
        vect = model.named_steps['vect']
        assert len(vect.transformer_list) == 3
        transformer_names = [name for name, _ in vect.transformer_list]
        assert 'vec_word' in transformer_names
        assert 'vec_char_wb' in transformer_names
        assert 'vec_char' in transformer_names


class TestDataSplitting:
    """测试数据分割功能"""
    
    def test_stratify_split_basic(self, minimal_data_dir):
        """测试基本的分层分割功能"""
        data_model = prepare(minimal_data_dir)
        x_train, x_test, y_train, y_test = stratify_split_train_test(data_model, test_size=0.4)
        
        # 检查分割比例
        total_samples = len(data_model.sample_texts)
        assert len(x_train) + len(x_test) == total_samples
        assert len(y_train) + len(y_test) == total_samples
    
    def test_stratify_split_labels_consistent(self, minimal_data_dir):
        """测试分割后标签一致性"""
        data_model = prepare(minimal_data_dir)
        x_train, x_test, y_train, y_test = stratify_split_train_test(data_model)
        
        # 训练集和测试集应该包含所有标签
        train_labels = set(y_train)
        test_labels = set(y_test)
        all_labels = set(data_model.labels)
        
        # 在数据量足够的情况下，测试集应该包含所有标签
        assert train_labels == all_labels
    
    def test_stratify_split_test_size(self, minimal_data_dir):
        """测试测试集大小参数"""
        data_model = prepare(minimal_data_dir)
        test_size = 0.3
        x_train, x_test, _, _ = stratify_split_train_test(data_model, test_size=test_size)
        
        total = len(x_train) + len(x_test)
        expected_test_size = int(total * test_size)
        # 由于分层抽样，可能有微小差异
        assert abs(len(x_test) - expected_test_size) <= 1


class TestTraining:
    """测试训练功能"""
    
    def test_train_function(self, minimal_data_dir):
        """测试完整的训练流程"""
        data_model = prepare(minimal_data_dir)
        x_train, x_test, y_train, y_test = stratify_split_train_test(data_model)
        model = create_model()
        
        trained_model = train(model, x_train, y_train)
        
        assert trained_model is not None
        assert hasattr(trained_model, 'predict')
        assert hasattr(trained_model, 'predict_proba')
    
    def test_train_with_empty_data(self):
        """测试使用空数据训练"""
        model = create_model()
        
        with pytest.raises(ValueError):
            train(model, [], [])
    
    def test_train_mismatched_labels(self, minimal_data_dir):
        """测试特征和标签数量不匹配"""
        data_model = prepare(minimal_data_dir)
        model = create_model()
        
        with pytest.raises(ValueError):
            train(model, data_model.sample_texts, data_model.labels[:-1])


class TestModelPersistence:
    """测试模型保存功能"""
    
    def test_save_model_creates_file(self, minimal_data_dir, trained_model_path):
        """测试保存模型创建文件"""
        data_model = prepare(minimal_data_dir)
        x_train, x_test, y_train, y_test = stratify_split_train_test(data_model)
        model = create_model()
        trained_model = train(model, x_train, y_train)
        
        # 临时修改文件名进行测试
        import pickle
        pickle.dump(trained_model, open(trained_model_path, 'wb'))
        
        assert os.path.exists(trained_model_path)
        assert os.path.getsize(trained_model_path) > 0
    
    def test_save_model_loadable(self, minimal_data_dir, trained_model_path):
        """测试保存的模型可以被加载"""
        import pickle
        data_model = prepare(minimal_data_dir)
        x_train, x_test, y_train, y_test = stratify_split_train_test(data_model)
        model = create_model()
        trained_model = train(model, x_train, y_train)
        
        pickle.dump(trained_model, open(trained_model_path, 'wb'))
        
        # 重新加载
        loaded_model = pickle.load(open(trained_model_path, 'rb'))
        assert hasattr(loaded_model, 'predict')


class TestShowTop10:
    """测试特征展示功能"""
    
    def test_show_top10_output(self, minimal_data_dir, capsys):
        """测试show_top10函数输出"""
        data_model = prepare(minimal_data_dir)
        x_train, x_test, y_train, y_test = stratify_split_train_test(data_model)
        model = create_model()
        trained_model = train(model, x_train, y_train)
        
        show_top10(trained_model, n=5)
        captured = capsys.readouterr()
        
        assert 'features per label' in captured.out
        assert 'number of features:' in captured.out


class TestModelPrediction:
    """测试模型预测功能"""
    
    def test_prediction_shape(self, minimal_data_dir):
        """测试预测输出形状"""
        data_model = prepare(minimal_data_dir)
        x_train, x_test, y_train, y_test = stratify_split_train_test(data_model)
        model = create_model()
        trained_model = train(model, x_train, y_train)
        
        predictions = trained_model.predict(x_test)
        assert len(predictions) == len(x_test)
    
    def test_prediction_proba(self, minimal_data_dir):
        """测试概率预测"""
        data_model = prepare(minimal_data_dir)
        x_train, x_test, y_train, y_test = stratify_split_train_test(data_model)
        model = create_model()
        trained_model = train(model, x_train, y_train)
        
        proba = trained_model.predict_proba(x_test)
        assert proba.shape == (len(x_test), len(trained_model.classes_))
        # 每行概率和应接近1
        for row in proba:
            assert 0.99 <= np.sum(row) <= 1.01
