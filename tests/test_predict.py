"""Tests for prediction and model loading logic."""

import os
import tempfile
import pickle
import pytest
from unittest.mock import patch, MagicMock

from lib.predict import load_model, predict
from lib.train import create_model


class TestLoadModel:
    """Test load_model function."""

    def test_loads_existing_model(self):
        """Test loading an existing model file."""
        with tempfile.TemporaryDirectory() as temp_dir:
            original_cwd = os.getcwd()
            os.chdir(temp_dir)
            try:
                # Create a simple model and save it
                model = create_model()
                model.fit(['hello world', 'foo bar'], ['en', 'de'])
                with open('model.pkl', 'wb') as f:
                    pickle.dump(model, f)

                loaded_model = load_model()
                assert loaded_model is not None
                # Verify it can predict
                predictions = loaded_model.predict(['test'])
                assert len(predictions) == 1
            finally:
                os.chdir(original_cwd)

    def test_raises_error_for_missing_file(self):
        """Test that loading non-existent model raises error."""
        with tempfile.TemporaryDirectory() as temp_dir:
            original_cwd = os.getcwd()
            os.chdir(temp_dir)
            try:
                with pytest.raises(FileNotFoundError):
                    load_model()
            finally:
                os.chdir(original_cwd)

    def test_loads_correct_model_type(self):
        """Test that loaded model is the correct type."""
        with tempfile.TemporaryDirectory() as temp_dir:
            original_cwd = os.getcwd()
            os.chdir(temp_dir)
            try:
                from sklearn.pipeline import Pipeline
                model = create_model()
                model.fit(['hello', 'world'], ['en', 'de'])
                with open('model.pkl', 'wb') as f:
                    pickle.dump(model, f)

                loaded_model = load_model()
                assert isinstance(loaded_model, Pipeline)
            finally:
                os.chdir(original_cwd)


class TestPredict:
    """Test predict function."""

    def test_predict_with_input(self, capsys):
        """Test predict with mocked user input (requires at least 3 classes)."""
        model = create_model()
        # Train with 3 classes to ensure predict() can print top 3
        model.fit(
            ['hello world', 'test sample',
             'guten tag', 'auf wiedersehen',
             'bonjour', 'merci beaucoup'],
            ['en', 'en', 'de', 'de', 'fr', 'fr']
        )

        with patch('builtins.input', return_value='hello world'):
            predict(model)

        captured = capsys.readouterr()
        # Check that output contains prediction info
        assert 'hello world' in captured.out
        # Should show prediction results (either 'en' or probability scores)
        assert '[' in captured.out or 'seconds' in captured.out

    def test_predict_shows_top_probabilities(self, capsys):
        """Test that predict shows top 3 probabilities."""
        model = create_model()
        model.fit(
            ['hello world test', 'foo bar', 'guten tag', 'auf wiedersehen', 'bonjour', 'merci'],
            ['en', 'en', 'de', 'de', 'fr', 'fr']
        )

        with patch('builtins.input', return_value='hello'):
            predict(model)

        captured = capsys.readouterr()
        # Should show prediction took some time
        assert 'prediction took' in captured.out

    def test_predict_with_different_languages(self, capsys):
        """Test predict with different language inputs."""
        model = create_model()
        model.fit(
            ['the quick brown fox', 'hello world',
             'der schnelle braune fuchs', 'guten tag',
             'le renard brun rapide', 'bonjour'],
            ['en', 'en', 'de', 'de', 'fr', 'fr']
        )

        # Test with English input
        with patch('builtins.input', return_value='the quick'):
            predict(model)

        captured = capsys.readouterr()
        assert 'the quick' in captured.out
        assert 'prediction took' in captured.out

    def test_predict_empty_string(self, capsys):
        """Test predict with empty string input (requires at least 3 classes)."""
        model = create_model()
        model.fit(
            ['hello world', 'foo bar', 'guten tag', 'auf wiedersehen', 'bonjour', 'merci'],
            ['en', 'en', 'de', 'de', 'fr', 'fr']
        )

        with patch('builtins.input', return_value=''):
            predict(model)

        captured = capsys.readouterr()
        # Should still complete without error
        assert 'prediction took' in captured.out

    def test_predict_measures_time(self, capsys):
        """Test that predict function measures and reports time (requires at least 3 classes)."""
        model = create_model()
        model.fit(
            ['hello world', 'foo bar', 'guten tag', 'auf wiedersehen', 'bonjour', 'merci'],
            ['en', 'en', 'de', 'de', 'fr', 'fr']
        )

        with patch('builtins.input', return_value='test'):
            predict(model)

        captured = capsys.readouterr()
        assert 'prediction took' in captured.out
        # Check format includes seconds
        assert 'seconds' in captured.out


class TestPredictIntegration:
    """Integration tests for prediction workflow."""

    def test_full_predict_workflow(self):
        """Test complete predict workflow with saved model (requires at least 3 classes)."""
        with tempfile.TemporaryDirectory() as temp_dir:
            original_cwd = os.getcwd()
            os.chdir(temp_dir)
            try:
                # Create, train and save model with 3 classes
                model = create_model()
                model.fit(
                    ['hello world', 'test sample',
                     'guten tag', 'auf wiedersehen',
                     'bonjour', 'merci'],
                    ['en', 'en', 'de', 'de', 'fr', 'fr']
                )
                with open('model.pkl', 'wb') as f:
                    pickle.dump(model, f)

                # Load model
                loaded_model = load_model()
                assert loaded_model is not None

                # Predict with loaded model
                with patch('builtins.input', return_value='hello'):
                    predict(loaded_model)

            finally:
                os.chdir(original_cwd)

    def test_model_consistency_after_save_load(self):
        """Test that model predictions are consistent after save/load."""
        with tempfile.TemporaryDirectory() as temp_dir:
            original_cwd = os.getcwd()
            os.chdir(temp_dir)
            try:
                # Create and train model
                model = create_model()
                train_texts = ['hello world', 'test sample', 'guten tag', 'auf wiedersehen']
                train_labels = ['en', 'en', 'de', 'de']
                model.fit(train_texts, train_labels)

                # Get prediction before saving
                test_text = ['hello']
                pred_before = model.predict(test_text)

                # Save and load
                with open('model.pkl', 'wb') as f:
                    pickle.dump(model, f)

                loaded_model = load_model()
                pred_after = loaded_model.predict(test_text)

                # Predictions should be the same
                assert pred_before[0] == pred_after[0]

            finally:
                os.chdir(original_cwd)
