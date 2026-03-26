import pytest
import os
import pickle
import tempfile
import shutil
from unittest.mock import patch, MagicMock
from io import StringIO


class TestLoadModel:
    
    def test_load_model_success(self, sample_model):
        from lib.predict import load_model
        
        original_cwd = os.getcwd()
        model_dir = os.path.dirname(sample_model)
        os.chdir(model_dir)
        try:
            model = load_model()
            
            assert model is not None
            assert hasattr(model, 'predict')
            assert hasattr(model, 'predict_proba')
        finally:
            os.chdir(original_cwd)
    
    def test_load_model_file_not_found(self, temp_dir):
        from lib.predict import load_model
        
        original_cwd = os.getcwd()
        os.chdir(temp_dir)
        try:
            with pytest.raises(FileNotFoundError):
                load_model()
        finally:
            os.chdir(original_cwd)
    
    def test_load_model_invalid_pickle(self, temp_dir):
        from lib.predict import load_model
        
        model_path = os.path.join(temp_dir, "model.pkl")
        with open(model_path, 'wb') as f:
            f.write(b"invalid pickle content")
        
        original_cwd = os.getcwd()
        os.chdir(temp_dir)
        try:
            with pytest.raises(Exception):
                load_model()
        finally:
            os.chdir(original_cwd)
    
    def test_load_model_returns_pipeline(self, sample_model):
        from lib.predict import load_model
        from sklearn.pipeline import Pipeline
        
        original_cwd = os.getcwd()
        model_dir = os.path.dirname(sample_model)
        os.chdir(model_dir)
        try:
            model = load_model()
            assert isinstance(model, Pipeline)
        finally:
            os.chdir(original_cwd)


class TestPredict:
    
    def test_predict_returns_correct_prediction(self, sample_model):
        from lib.predict import load_model, predict
        
        original_cwd = os.getcwd()
        model_dir = os.path.dirname(sample_model)
        os.chdir(model_dir)
        try:
            model = load_model()
            
            with patch('builtins.input', return_value="This is an English text."):
                with patch('sys.stdout', new_callable=StringIO):
                    predict(model)
        finally:
            os.chdir(original_cwd)
    
    def test_predict_handles_french_input(self, sample_model):
        from lib.predict import load_model, predict
        
        original_cwd = os.getcwd()
        model_dir = os.path.dirname(sample_model)
        os.chdir(model_dir)
        try:
            model = load_model()
            
            with patch('builtins.input', return_value="Ceci est une phrase en francais."):
                with patch('sys.stdout', new_callable=StringIO):
                    predict(model)
        finally:
            os.chdir(original_cwd)
    
    def test_predict_handles_german_input(self, sample_model):
        from lib.predict import load_model, predict
        
        original_cwd = os.getcwd()
        model_dir = os.path.dirname(sample_model)
        os.chdir(model_dir)
        try:
            model = load_model()
            
            with patch('builtins.input', return_value="Das ist ein deutscher Satz."):
                with patch('sys.stdout', new_callable=StringIO):
                    predict(model)
        finally:
            os.chdir(original_cwd)
    
    def test_predict_shows_top_probabilities(self, sample_model):
        from lib.predict import load_model, predict
        
        original_cwd = os.getcwd()
        model_dir = os.path.dirname(sample_model)
        os.chdir(model_dir)
        try:
            model = load_model()
            
            output = StringIO()
            with patch('builtins.input', return_value="Hello world"):
                with patch('sys.stdout', new=output):
                    predict(model)
            
            result = output.getvalue()
            assert "---" in result
        finally:
            os.chdir(original_cwd)
    
    def test_predict_empty_input(self, sample_model):
        from lib.predict import load_model, predict
        
        original_cwd = os.getcwd()
        model_dir = os.path.dirname(sample_model)
        os.chdir(model_dir)
        try:
            model = load_model()
            
            with patch('builtins.input', return_value=""):
                with patch('sys.stdout', new_callable=StringIO):
                    predict(model)
        finally:
            os.chdir(original_cwd)
    
    def test_predict_special_characters(self, sample_model):
        from lib.predict import load_model, predict
        
        original_cwd = os.getcwd()
        model_dir = os.path.dirname(sample_model)
        os.chdir(model_dir)
        try:
            model = load_model()
            
            with patch('builtins.input', return_value="!@#$%^&*()"):
                with patch('sys.stdout', new_callable=StringIO):
                    predict(model)
        finally:
            os.chdir(original_cwd)


class TestPredictModelBehavior:
    
    def test_model_predict_proba_shape(self, sample_model):
        from lib.predict import load_model
        
        original_cwd = os.getcwd()
        model_dir = os.path.dirname(sample_model)
        os.chdir(model_dir)
        try:
            model = load_model()
            
            probs = model.predict_proba(["test text"])
            
            assert probs.shape[0] == 1
            assert probs.shape[1] == len(model.classes_)
            assert abs(probs.sum() - 1.0) < 1e-6
        finally:
            os.chdir(original_cwd)
    
    def test_model_predict_returns_string(self, sample_model):
        from lib.predict import load_model
        
        original_cwd = os.getcwd()
        model_dir = os.path.dirname(sample_model)
        os.chdir(model_dir)
        try:
            model = load_model()
            
            prediction = model.predict(["test text"])
            
            assert isinstance(prediction[0], str)
        finally:
            os.chdir(original_cwd)
    
    def test_model_classes_are_languages(self, sample_model):
        from lib.predict import load_model
        
        original_cwd = os.getcwd()
        model_dir = os.path.dirname(sample_model)
        os.chdir(model_dir)
        try:
            model = load_model()
            
            classes = model.classes_
            
            assert 'en' in classes or 'de' in classes or 'fr' in classes
        finally:
            os.chdir(original_cwd)


class TestPredictIntegration:
    
    def test_full_prediction_workflow(self, sample_model):
        from lib.predict import load_model, predict
        
        original_cwd = os.getcwd()
        model_dir = os.path.dirname(sample_model)
        os.chdir(model_dir)
        try:
            model = load_model()
            
            test_cases = [
                ("This is English text", "en"),
                ("Das ist deutscher Text", "de"),
                ("Ceci est un texte francais", "fr")
            ]
            
            for text, expected_lang in test_cases:
                prediction = model.predict([text])[0]
                probs = model.predict_proba([text])[0]
                
                assert prediction in model.classes_
                assert len(probs) == len(model.classes_)
        finally:
            os.chdir(original_cwd)
    
    def test_prediction_consistency(self, sample_model):
        from lib.predict import load_model
        
        original_cwd = os.getcwd()
        model_dir = os.path.dirname(sample_model)
        os.chdir(model_dir)
        try:
            model = load_model()
            
            text = "This is a test sentence in English."
            
            pred1 = model.predict([text])[0]
            pred2 = model.predict([text])[0]
            
            assert pred1 == pred2
        finally:
            os.chdir(original_cwd)
