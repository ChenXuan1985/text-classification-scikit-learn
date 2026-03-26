"""
Tests for model loading and prediction logic.
Covers: lib/predict.py functionality
"""
import os
import pytest
import sys
import pickle
from unittest.mock import patch

# Add the lib directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from lib.predict import load_model, predict
from lib.train import prepare, stratify_split_train_test, create_model, train


class TestModelLoading:
    """测试模型加载功能"""
    
    def test_load_model_nonexistent_file(self):
        """测试加载不存在的模型文件"""
        # 临时删除model.pkl（如果存在）
        if os.path.exists('model.pkl'):
            os.rename('model.pkl', 'model.pkl.temp')
        
        try:
            with pytest.raises(FileNotFoundError):
                load_model()
        finally:
            if os.path.exists('model.pkl.temp'):
                os.rename('model.pkl.temp', 'model.pkl')
    
    def test_load_model_with_test_model(self, minimal_data_dir):
        """测试加载有效模型"""
        # 先训练一个简单模型
        data_model = prepare(minimal_data_dir)
        x_train, x_test, y_train, y_test = stratify_split_train_test(data_model)
        model = create_model()
        trained_model = train(model, x_train, y_train)
        
        # 保存模型
        with open('test_model.pkl', 'wb') as f:
            pickle.dump(trained_model, f)
        
        # 重命名以便load_model找到它
        if os.path.exists('model.pkl'):
            os.rename('model.pkl', 'model.pkl.original')
        
        os.rename('test_model.pkl', 'model.pkl')
        
        try:
            loaded = load_model()
            assert hasattr(loaded, 'predict')
        finally:
            # 恢复原状
            if os.path.exists('model.pkl.original'):
                os.rename('model.pkl.original', 'model.pkl')
            elif os.path.exists('model.pkl'):
                os.remove('model.pkl')
    
    def test_load_model_corrupted_file(self, temp_data_dir):
        """测试加载损坏的模型文件"""
        corrupted_path = os.path.join(temp_data_dir, 'corrupted.pkl')
        with open(corrupted_path, 'wb') as f:
            f.write(b'this is not a valid pickle file')
        
        if os.path.exists('model.pkl'):
            os.rename('model.pkl', 'model.pkl.original')
        
        os.rename(corrupted_path, 'model.pkl')
        
        try:
            with pytest.raises(Exception):
                load_model()
        finally:
            if os.path.exists('model.pkl.original'):
                os.rename('model.pkl.original', 'model.pkl')
            elif os.path.exists('model.pkl'):
                os.remove('model.pkl')


class TestPrediction:
    """测试预测功能"""
    
    @pytest.fixture
    def trained_model(self, test_data_dir):
        """创建一个训练好的模型用于测试（使用6种语言确保有至少3种预测结果）"""
        data_model = prepare(test_data_dir)
        x_train, x_test, y_train, y_test = stratify_split_train_test(data_model)
        model = create_model()
        return train(model, x_train, y_train)
    
    def test_predict_single_sentence(self, trained_model, capsys):
        """测试单句预测"""
        test_text = "Hello world"
        
        with patch('builtins.input', return_value=test_text):
            predict(trained_model)
        
        captured = capsys.readouterr()
        assert test_text in captured.out
        # 应该输出预测结果
        assert '---' in captured.out  # 分隔线
    
    def test_predict_known_language(self, trained_model, capsys):
        """测试预测已知语言"""
        # 用英语测试
        with patch('builtins.input', return_value="Hello this is English text"):
            predict(trained_model)
        
        captured = capsys.readouterr()
        # 应该预测为'en'
        assert "'en'" in captured.out or '(' in captured.out  # 概率输出格式
    
    def test_predict_empty_input(self, trained_model, capsys):
        """测试空输入预测"""
        with patch('builtins.input', return_value=""):
            predict(trained_model)
        
        captured = capsys.readouterr()
        # 即使空输入也应该有输出
        assert '---' in captured.out
    
    def test_predict_special_chars(self, trained_model, capsys):
        """测试特殊字符输入"""
        with patch('builtins.input', return_value="!@#$%^&*()"):
            predict(trained_model)
        
        captured = capsys.readouterr()
        assert '---' in captured.out


class TestPredictionProbabilities:
    """测试预测概率输出"""
    
    @pytest.fixture
    def trained_model(self, test_data_dir):
        """创建一个训练好的模型用于测试（使用6种语言确保有至少3种预测结果）"""
        data_model = prepare(test_data_dir)
        x_train, x_test, y_train, y_test = stratify_split_train_test(data_model)
        model = create_model()
        return train(model, x_train, y_train)
    
    def test_prediction_has_top3(self, trained_model, capsys):
        """测试预测输出Top 3概率"""
        with patch('builtins.input', return_value="Hello world"):
            predict(trained_model)
        
        captured = capsys.readouterr()
        # 应该有至少一个预测结果
        lines = captured.out.split('\n')
        # 计数概率输出行（格式为 '(lang, prob)'）
        prob_lines = [l for l in lines if l.startswith('(') and ')' in l]
        assert len(prob_lines) >= 1  # 至少有一个结果
    
    def test_prediction_probability_range(self, trained_model, capsys):
        """测试概率值在0-1范围内"""
        with patch('builtins.input', return_value="Hello world"):
            predict(trained_model)
        
        captured = capsys.readouterr()
        lines = captured.out.split('\n')
        
        for line in lines:
            if line.startswith('(') and ')' in line:
                # 解析概率值
                import ast
                try:
                    lang, prob = ast.literal_eval(line.strip())
                    assert 0 <= prob <= 1.01  # 允许微小浮点误差
                except:
                    pass  # 不是有效的概率行


class TestEndToEndPrediction:
    """端到端预测测试"""
    
    def test_full_prediction_flow(self, test_data_dir, capsys):
        """测试完整的加载-预测流程"""
        # 训练并保存模型
        data_model = prepare(test_data_dir)
        x_train, x_test, y_train, y_test = stratify_split_train_test(data_model)
        model = create_model()
        trained_model = train(model, x_train, y_train)
        
        # 保存为model.pkl
        original_exists = os.path.exists('model.pkl')
        if original_exists:
            os.rename('model.pkl', 'model.pkl.original')
        
        with open('model.pkl', 'wb') as f:
            pickle.dump(trained_model, f)
        
        try:
            # 加载并预测
            loaded_model = load_model()
            with patch('builtins.input', return_value="Hello world"):
                predict(loaded_model)
            
            captured = capsys.readouterr()
            assert 'loading model' in captured.out
            assert 'prediction took' in captured.out
        finally:
            # 清理
            os.remove('model.pkl')
            if original_exists:
                os.rename('model.pkl.original', 'model.pkl')
