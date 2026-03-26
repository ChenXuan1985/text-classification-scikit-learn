"""Tests for training pipeline logic."""

import os
import tempfile
import shutil
import pickle
import pytest
import numpy as np
from sklearn.pipeline import Pipeline

from lib.train import (
    DataModel,
    prepare,
    no_number_preprocessor,
    stratify_split_train_test,
    create_model,
    train,
    save_model,
    evaluate_test_set,
)


class TestNoNumberPreprocessor:
    """Test no_number_preprocessor function."""

    def test_removes_digits(self):
        """Test that digits are removed from text."""
        input_text = "Hello123World456"
        result = no_number_preprocessor(input_text)
        assert result == "HelloWorld"

    def test_handles_no_digits(self):
        """Test text without digits remains unchanged."""
        input_text = "Hello World"
        result = no_number_preprocessor(input_text)
        assert result == "Hello World"

    def test_handles_only_digits(self):
        """Test text with only digits becomes empty."""
        input_text = "123456"
        result = no_number_preprocessor(input_text)
        assert result == ""

    def test_handles_empty_string(self):
        """Test empty string handling."""
        result = no_number_preprocessor("")
        assert result == ""

    def test_handles_mixed_content(self):
        """Test mixed alphanumeric content."""
        input_text = "Test2024Data1990"
        result = no_number_preprocessor(input_text)
        assert result == "TestData"


class TestDataModel:
    """Test DataModel class."""

    def test_initialization(self):
        """Test DataModel initializes with empty lists."""
        model = DataModel()
        assert model.sample_texts == []
        assert model.labels == []

    def test_can_add_samples(self):
        """Test that samples can be added to DataModel."""
        model = DataModel()
        model.sample_texts.append("Sample text")
        model.labels.append("en")
        assert len(model.sample_texts) == 1
        assert len(model.labels) == 1


class TestPrepare:
    """Test prepare function for data loading."""

    def test_prepare_with_valid_data(self):
        """Test prepare with valid data directory structure."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create language subdirectories with sample files
            for lang in ['en', 'de']:
                lang_dir = os.path.join(temp_dir, lang)
                os.makedirs(lang_dir)
                sample_file = os.path.join(lang_dir, f'{lang}_20240101.txt')
                with open(sample_file, 'w') as f:
                    f.write(f'This is {lang} text sample 1\n')
                    f.write(f'This is {lang} text sample 2\n')

            result = prepare(temp_dir)

            assert len(result.sample_texts) == 4  # 2 samples per language
            assert len(result.labels) == 4
            assert 'en' in result.labels
            assert 'de' in result.labels

    def test_prepare_applies_preprocessor(self):
        """Test that prepare applies no_number_preprocessor."""
        with tempfile.TemporaryDirectory() as temp_dir:
            lang_dir = os.path.join(temp_dir, 'en')
            os.makedirs(lang_dir)
            sample_file = os.path.join(lang_dir, 'en_20240101.txt')
            with open(sample_file, 'w') as f:
                f.write('Test123 with numbers456\n')

            result = prepare(temp_dir)

            assert 'Test with numbers' in result.sample_texts[0]
            assert '123' not in result.sample_texts[0]

    def test_prepare_empty_directory(self):
        """Test prepare with empty directory."""
        with tempfile.TemporaryDirectory() as temp_dir:
            result = prepare(temp_dir)
            assert len(result.sample_texts) == 0
            assert len(result.labels) == 0

    def test_prepare_ignores_non_directory_files(self):
        """Test that prepare ignores files at root level."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create a file at root level (should be ignored)
            with open(os.path.join(temp_dir, 'readme.txt'), 'w') as f:
                f.write('This should be ignored\n')

            # Create valid language directory
            lang_dir = os.path.join(temp_dir, 'en')
            os.makedirs(lang_dir)
            sample_file = os.path.join(lang_dir, 'en_20240101.txt')
            with open(sample_file, 'w') as f:
                f.write('Valid sample\n')

            result = prepare(temp_dir)

            assert len(result.sample_texts) == 1
            assert result.labels[0] == 'en'


class TestStratifySplitTrainTest:
    """Test stratify_split_train_test function."""

    def test_split_creates_train_and_test(self):
        """Test that split creates train and test sets."""
        data_model = DataModel()
        # Create balanced dataset
        for i in range(10):
            data_model.sample_texts.append(f'Sample {i}')
            data_model.labels.append('en' if i < 5 else 'de')

        x_train, x_test, y_train, y_test = stratify_split_train_test(data_model, test_size=0.4)

        assert len(x_train) == 6
        assert len(x_test) == 4
        assert len(y_train) == 6
        assert len(y_test) == 4

    def test_split_maintains_stratification(self):
        """Test that stratification maintains label distribution."""
        data_model = DataModel()
        # Create balanced dataset: 6 en, 6 de
        for i in range(6):
            data_model.sample_texts.append(f'English sample {i}')
            data_model.labels.append('en')
            data_model.sample_texts.append(f'German sample {i}')
            data_model.labels.append('de')

        x_train, x_test, y_train, y_test = stratify_split_train_test(data_model, test_size=0.5)

        # Check that both train and test have both labels
        assert 'en' in y_train and 'de' in y_train
        assert 'en' in y_test and 'de' in y_test

    def test_split_with_insufficient_data(self):
        """Test split with very small dataset - needs at least 2 samples per class."""
        data_model = DataModel()
        # Minimum: 2 samples per class for stratified split
        data_model.sample_texts = ['Sample 1', 'Sample 2', 'Sample 3', 'Sample 4']
        data_model.labels = ['en', 'en', 'de', 'de']

        # This should work with 2 samples per class minimum
        x_train, x_test, y_train, y_test = stratify_split_train_test(data_model, test_size=0.5)

        assert len(x_train) + len(x_test) == 4
        assert 'en' in y_train and 'de' in y_train


class TestCreateModel:
    """Test create_model function."""

    def test_creates_pipeline(self):
        """Test that create_model returns a Pipeline."""
        model = create_model()
        assert isinstance(model, Pipeline)

    def test_pipeline_has_correct_steps(self):
        """Test that pipeline has vect and clf steps."""
        model = create_model()
        assert 'vect' in model.named_steps
        assert 'clf' in model.named_steps

    def test_classifier_is_multinomial_nb(self):
        """Test that classifier is MultinomialNB."""
        from sklearn.naive_bayes import MultinomialNB
        model = create_model()
        assert isinstance(model.named_steps['clf'], MultinomialNB)


class TestTrain:
    """Test train function."""

    def test_train_fits_model(self):
        """Test that train fits the model with data."""
        model = create_model()
        x_train = ['hello world', 'foo bar', 'test sample', 'another text']
        y_train = ['en', 'en', 'de', 'de']

        trained_model = train(model, x_train, y_train)

        assert trained_model is not None
        # Check that the model has been fitted by checking if it can predict
        predictions = trained_model.predict(['hello'])
        assert len(predictions) == 1


class TestSaveModel:
    """Test save_model function."""

    def test_saves_model_to_file(self):
        """Test that model is saved to pickle file."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Change to temp directory for model saving
            original_cwd = os.getcwd()
            os.chdir(temp_dir)
            try:
                model = create_model()
                # Fit model with minimal data
                model.fit(['hello world', 'foo bar'], ['en', 'de'])
                save_model(model)

                assert os.path.exists('model.pkl')
                # Verify it can be loaded
                with open('model.pkl', 'rb') as f:
                    loaded_model = pickle.load(f)
                assert loaded_model is not None
            finally:
                os.chdir(original_cwd)


class TestEvaluateTestSet:
    """Test evaluate_test_set function."""

    def test_evaluate_prints_report(self, capsys):
        """Test that evaluate_test_set produces classification report."""
        model = create_model()
        x_train = ['hello world test', 'foo bar baz', 'guten tag', 'auf wiedersehen']
        y_train = ['en', 'en', 'de', 'de']
        model.fit(x_train, y_train)

        x_test = ['hello', 'guten']
        y_test = ['en', 'de']

        evaluate_test_set(model, x_test, y_test)

        captured = capsys.readouterr()
        # Check that report contains expected labels
        assert 'en' in captured.out or 'de' in captured.out or 'accuracy' in captured.out.lower()


class TestIntegration:
    """Integration tests for the full training pipeline."""

    def test_full_training_pipeline(self):
        """Test the complete training pipeline with minimal data."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create minimal dataset
            for lang in ['en', 'de']:
                lang_dir = os.path.join(temp_dir, lang)
                os.makedirs(lang_dir)
                sample_file = os.path.join(lang_dir, f'{lang}_20240101.txt')
                with open(sample_file, 'w') as f:
                    for i in range(5):
                        f.write(f'{lang} sample text number {i}\n')

            # Prepare data
            data_model = prepare(temp_dir)
            assert len(data_model.sample_texts) == 10

            # Split data
            x_train, x_test, y_train, y_test = stratify_split_train_test(data_model, test_size=0.4)
            assert len(x_train) == 6
            assert len(x_test) == 4

            # Create and train model
            model = create_model()
            trained_model = train(model, x_train, y_train)
            assert trained_model is not None

            # Verify model can predict
            predictions = trained_model.predict(x_test)
            assert len(predictions) == len(x_test)
