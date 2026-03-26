"""
Tests for data preparation and reading logic.
Covers: lib/data.py and data preparation functions in lib/train.py
"""
import os
import pytest
import sys

# Add the lib directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from lib.data import get_languages_from_file
from lib.train import prepare, no_number_preprocessor, DataModel


class TestGetLanguagesFromFile:
    """测试从文件读取语言代码的功能"""
    
    def test_read_iso_file(self):
        """测试读取标准ISO-639-1文件"""
        result = get_languages_from_file('iso-639-1.csv')
        assert isinstance(result, list)
        assert len(result) >= 6  # 至少有6种语言
        assert 'en' in result
        assert 'zh' in result
    
    def test_read_nonexistent_file(self):
        """测试读取不存在的文件"""
        with pytest.raises(FileNotFoundError):
            get_languages_from_file('nonexistent_file.csv')
    
    def test_empty_language_file(self, temp_data_dir):
        """测试读取空文件"""
        empty_file = os.path.join(temp_data_dir, 'empty.csv')
        with open(empty_file, 'w') as f:
            pass
        
        result = get_languages_from_file(empty_file)
        assert result == []
    
    def test_language_file_with_comments(self, temp_data_dir):
        """测试读取包含注释的语言文件"""
        test_file = os.path.join(temp_data_dir, 'test_langs.csv')
        with open(test_file, 'w') as f:
            f.write('en;English\n')
            f.write('de;German\n')
            f.write('fr;French\n')
        
        result = get_languages_from_file(test_file)
        assert result == ['en', 'de', 'fr']


class TestDataPreparation:
    """测试数据准备功能"""
    
    def test_prepare_empty_directory(self, temp_data_dir):
        """测试从空目录准备数据"""
        result = prepare(temp_data_dir)
        assert len(result.sample_texts) == 0
        assert len(result.labels) == 0
    
    def test_prepare_with_test_data(self, test_data_dir):
        """测试从测试数据目录准备数据"""
        result = prepare(test_data_dir)
        
        assert isinstance(result, DataModel)
        assert hasattr(result, 'sample_texts')
        assert hasattr(result, 'labels')
        assert len(result.sample_texts) > 0
        assert len(result.labels) > 0
        assert len(result.sample_texts) == len(result.labels)
    
    def test_prepare_correct_labels(self, test_data_dir):
        """测试标签是否正确对应"""
        result = prepare(test_data_dir)
        
        # 检查是否有预期的语言标签
        expected_langs = {'en', 'de', 'fr', 'es', 'zh', 'ja'}
        actual_langs = set(result.labels)
        assert actual_langs.issubset(expected_langs)


class TestTextPreprocessing:
    """测试文本预处理功能"""
    
    def test_no_number_preprocessor_basic(self):
        """测试基本的数字移除功能"""
        input_text = "Hello 123 World 456"
        result = no_number_preprocessor(input_text)
        assert '123' not in result
        assert '456' not in result
        assert 'Hello' in result
        assert 'World' in result
    
    def test_no_number_preprocessor_no_numbers(self):
        """测试没有数字的文本"""
        input_text = "Hello World without numbers"
        result = no_number_preprocessor(input_text)
        assert result == input_text
    
    def test_no_number_preprocessor_special_chars(self):
        """测试包含特殊字符的文本"""
        input_text = "Test!@#$%^&*() 123"
        result = no_number_preprocessor(input_text)
        assert '123' not in result
        assert '!@#$%^&*()' in result
    
    def test_no_number_preprocessor_empty_string(self):
        """测试空字符串"""
        input_text = ""
        result = no_number_preprocessor(input_text)
        assert result == ""
    
    def test_no_number_preprocessor_only_numbers(self):
        """测试只有数字的文本"""
        input_text = "1234567890"
        result = no_number_preprocessor(input_text)
        assert result == "" or result.isspace()


class TestDataModel:
    """测试DataModel类"""
    
    def test_datamodel_initialization(self):
        """测试DataModel初始化"""
        dm = DataModel()
        assert hasattr(dm, 'sample_texts')
        assert hasattr(dm, 'labels')
        assert dm.sample_texts == []
        assert dm.labels == []
    
    def test_datamodel_add_data(self):
        """测试向DataModel添加数据"""
        dm = DataModel()
        dm.sample_texts.append("Test text 1")
        dm.sample_texts.append("Test text 2")
        dm.labels.append("en")
        dm.labels.append("de")
        
        assert len(dm.sample_texts) == 2
        assert len(dm.labels) == 2
        assert dm.sample_texts[0] == "Test text 1"
        assert dm.labels[0] == "en"
