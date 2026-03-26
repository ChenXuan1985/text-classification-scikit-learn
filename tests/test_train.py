import pytest
import os
import pickle
import tempfile
import shutil
from unittest.mock import patch, MagicMock
import numpy as np


class TestNoNumberPreprocessor:
    
    def test_removes_single_digit(self):
        from lib.train import no_number_preprocessor
        
        result = no_number_preprocessor("text123word")
        assert result == "textword"
    
    def test_removes_multiple_digit_groups(self):
        from lib.train import no_number_preprocessor
        
        result = no_number_preprocessor("abc123def456ghi")
        assert result == "abcdefghi"
    
    def test_preserves_text_without_numbers(self):
        from lib.train import no_number_preprocessor
        
        result = no_number_preprocessor("Hello World")
        assert result == "Hello World"
    
    def test_handles_only_numbers(self):
        from lib.train import no_number_preprocessor
        
        result = no_number_preprocessor("123456")
        assert result == ""
    
    def test_handles_empty_string(self):
        from lib.train import no_number_preprocessor
        
        result = no_number_preprocessor("")
        assert result == ""
    
    def test_handles_mixed_content(self):
        from lib.train import no_number_preprocessor
        
        result = no_number_preprocessor("Test 123 测试 456 中文")
        assert "123" not in result
        assert "456" not in result
        assert "Test" in result
        assert "测试" in result


class TestDataModel:
    
    def test_data_model_initialization(self):
        from lib.train import DataModel
        
        dm = DataModel()
        
        assert dm.sample_texts == []
        assert dm.labels == []
    
    def test_data_model_can_append_data(self):
        from lib.train import DataModel
        
        dm = DataModel()
        dm.sample_texts.append("test text")
        dm.labels.append("en")
        
        assert len(dm.sample_texts) == 1
        assert len(dm.labels) == 1
        assert dm.sample_texts[0] == "test text"
        assert dm.labels[0] == "en"


class TestPrepare:
    
    def test_prepare_loads_data_correctly(self, sample_data_dir):
        from lib.train import prepare
        
        corpus = prepare(sample_data_dir)
        
        assert len(corpus.sample_texts) > 0
        assert len(corpus.labels) > 0
        assert len(corpus.sample_texts) == len(corpus.labels)
    
    def test_prepare_detects_all_labels(self, sample_data_dir):
        from lib.train import prepare
        
        corpus = prepare(sample_data_dir)
        
        unique_labels = set(corpus.labels)
        assert "en" in unique_labels
        assert "de" in unique_labels
        assert "fr" in unique_labels
    
    def test_prepare_returns_data_model_instance(self, sample_data_dir):
        from lib.train import prepare, DataModel
        
        corpus = prepare(sample_data_dir)
        
        assert isinstance(corpus, DataModel)
    
    def test_prepare_applies_preprocessing(self, sample_data_dir):
        from lib.train import prepare
        
        corpus = prepare(sample_data_dir)
        
        for text in corpus.sample_texts:
            assert not any(c.isdigit() for c in text)
    
    def test_prepare_handles_empty_directory(self, empty_data_dir):
        from lib.train import prepare
        
        corpus = prepare(empty_data_dir)
        
        assert len(corpus.sample_texts) == 0
        assert len(corpus.labels) == 0
    
    def test_prepare_handles_nonexistent_directory(self):
        from lib.train import prepare
        
        with pytest.raises(FileNotFoundError):
            prepare("/nonexistent/directory")


class TestStratifySplitTrainTest:
    
    def test_split_returns_correct_types(self, sample_data_dir):
        from lib.train import prepare, stratify_split_train_test
        
        corpus = prepare(sample_data_dir)
        x_train, x_test, y_train, y_test = stratify_split_train_test(corpus)
        
        assert isinstance(x_train, list)
        assert isinstance(x_test, list)
        assert isinstance(y_train, list)
        assert isinstance(y_test, list)
    
    def test_split_respects_test_size(self, sample_data_dir):
        from lib.train import prepare, stratify_split_train_test
        
        corpus = prepare(sample_data_dir)
        total = len(corpus.sample_texts)
        
        x_train, x_test, y_train, y_test = stratify_split_train_test(corpus, test_size=0.4)
        
        assert len(x_train) + len(x_test) == total
        assert len(x_test) >= int(total * 0.3)
        assert len(x_test) <= int(total * 0.5)
    
    def test_split_maintains_stratification(self, sample_data_dir):
        from lib.train import prepare, stratify_split_train_test
        from collections import Counter
        
        corpus = prepare(sample_data_dir)
        original_dist = Counter(corpus.labels)
        
        x_train, x_test, y_train, y_test = stratify_split_train_test(corpus, test_size=0.5)
        
        train_dist = Counter(y_train)
        test_dist = Counter(y_test)
        
        for label in original_dist:
            if original_dist[label] >= 2:
                assert label in train_dist
                assert label in test_dist


class TestCreateModel:
    
    def test_create_model_returns_pipeline(self):
        from lib.train import create_model
        from sklearn.pipeline import Pipeline
        
        model = create_model()
        
        assert isinstance(model, Pipeline)
    
    def test_create_model_has_correct_steps(self):
        from lib.train import create_model
        
        model = create_model()
        
        assert len(model.steps) == 2
        assert model.steps[0][0] == 'vect'
        assert model.steps[1][0] == 'clf'
    
    def test_create_model_has_feature_union(self):
        from lib.train import create_model
        from sklearn.pipeline import FeatureUnion
        
        model = create_model()
        
        assert isinstance(model.named_steps['vect'], FeatureUnion)
    
    def test_create_model_has_naive_bayes_classifier(self):
        from lib.train import create_model
        from sklearn.naive_bayes import MultinomialNB
        
        model = create_model()
        
        assert isinstance(model.named_steps['clf'], MultinomialNB)


class TestTrain:
    
    def test_train_returns_fitted_pipeline(self, sample_data_dir):
        from lib.train import prepare, create_model, train, stratify_split_train_test
        
        corpus = prepare(sample_data_dir)
        x_train, x_test, y_train, y_test = stratify_split_train_test(corpus)
        model = create_model()
        
        fitted_model = train(model, x_train, y_train)
        
        assert hasattr(fitted_model, 'predict')
        assert fitted_model == model
    
    def test_train_model_can_predict(self, sample_data_dir):
        from lib.train import prepare, create_model, train, stratify_split_train_test
        
        corpus = prepare(sample_data_dir)
        x_train, x_test, y_train, y_test = stratify_split_train_test(corpus)
        model = create_model()
        
        fitted_model = train(model, x_train, y_train)
        predictions = fitted_model.predict(x_test)
        
        assert len(predictions) == len(x_test)


class TestSaveModel:
    
    def test_save_model_creates_file(self, sample_data_dir, temp_dir):
        from lib.train import prepare, create_model, train, stratify_split_train_test, save_model
        
        corpus = prepare(sample_data_dir)
        x_train, x_test, y_train, y_test = stratify_split_train_test(corpus)
        model = create_model()
        fitted_model = train(model, x_train, y_train)
        
        original_cwd = os.getcwd()
        os.chdir(temp_dir)
        try:
            save_model(fitted_model)
            
            assert os.path.exists("model.pkl")
        finally:
            os.chdir(original_cwd)
    
    def test_save_model_file_is_loadable(self, sample_data_dir, temp_dir):
        from lib.train import prepare, create_model, train, stratify_split_train_test, save_model
        
        corpus = prepare(sample_data_dir)
        x_train, x_test, y_train, y_test = stratify_split_train_test(corpus)
        model = create_model()
        fitted_model = train(model, x_train, y_train)
        
        original_cwd = os.getcwd()
        os.chdir(temp_dir)
        try:
            save_model(fitted_model)
            
            with open("model.pkl", 'rb') as f:
                loaded_model = pickle.load(f)
            
            assert hasattr(loaded_model, 'predict')
        finally:
            os.chdir(original_cwd)


class TestEvaluateTestSet:
    
    def test_evaluate_test_set_runs_without_error(self, sample_data_dir):
        from lib.train import prepare, create_model, train, stratify_split_train_test, evaluate_test_set
        
        corpus = prepare(sample_data_dir)
        x_train, x_test, y_train, y_test = stratify_split_train_test(corpus)
        model = create_model()
        fitted_model = train(model, x_train, y_train)
        
        evaluate_test_set(fitted_model, x_test, y_test)


class TestShowTop10:
    
    def test_show_top10_runs_without_error(self, sample_data_dir):
        from lib.train import prepare, create_model, train, stratify_split_train_test, show_top10
        
        corpus = prepare(sample_data_dir)
        x_train, x_test, y_train, y_test = stratify_split_train_test(corpus)
        model = create_model()
        fitted_model = train(model, x_train, y_train)
        
        show_top10(fitted_model, n=5)
    
    def test_show_top10_custom_n(self, sample_data_dir):
        from lib.train import prepare, create_model, train, stratify_split_train_test, show_top10
        
        corpus = prepare(sample_data_dir)
        x_train, x_test, y_train, y_test = stratify_split_train_test(corpus)
        model = create_model()
        fitted_model = train(model, x_train, y_train)
        
        show_top10(fitted_model, n=3)


class TestIntegration:
    
    def test_full_training_pipeline(self, sample_data_dir, temp_dir):
        from lib.train import prepare, create_model, train, stratify_split_train_test, save_model
        
        corpus = prepare(sample_data_dir)
        x_train, x_test, y_train, y_test = stratify_split_train_test(corpus)
        model = create_model()
        fitted_model = train(model, x_train, y_train)
        
        predictions = fitted_model.predict(x_test)
        assert len(predictions) == len(x_test)
        
        probs = fitted_model.predict_proba(x_test)
        assert probs.shape[0] == len(x_test)
        
        original_cwd = os.getcwd()
        os.chdir(temp_dir)
        try:
            save_model(fitted_model)
            assert os.path.exists("model.pkl")
        finally:
            os.chdir(original_cwd)
    
    def test_model_predicts_correct_languages(self, sample_data_dir):
        from lib.train import prepare, create_model, train, stratify_split_train_test
        
        corpus = prepare(sample_data_dir)
        x_train, x_test, y_train, y_test = stratify_split_train_test(corpus)
        model = create_model()
        fitted_model = train(model, x_train, y_train)
        
        test_texts = [
            "This is definitely an English sentence.",
            "Das ist ein deutscher Satz.",
            "Ceci est une phrase en francais."
        ]
        expected = ["en", "de", "fr"]
        
        predictions = fitted_model.predict(test_texts)
        
        for pred, exp in zip(predictions, expected):
            assert pred == exp
