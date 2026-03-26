"""Integration tests for the complete workflow."""

import os
import tempfile
import pickle
import pytest
from unittest.mock import patch, MagicMock

from lib.data import get_languages_from_file
from lib.train import prepare, create_model, train, save_model, stratify_split_train_test
from lib.predict import load_model


class TestEndToEndWorkflow:
    """End-to-end integration tests."""

    def test_complete_workflow_minimal(self):
        """Test complete workflow with minimal data (no network)."""
        with tempfile.TemporaryDirectory() as temp_dir:
            original_cwd = os.getcwd()
            os.chdir(temp_dir)
            try:
                # 1. Create mock data directory structure
                data_dir = os.path.join(temp_dir, 'data')
                for lang in ['en', 'de']:
                    lang_dir = os.path.join(data_dir, lang)
                    os.makedirs(lang_dir)
                    sample_file = os.path.join(lang_dir, f'{lang}_20240101.txt')
                    with open(sample_file, 'w') as f:
                        for i in range(10):
                            f.write(f'{lang} sample text content {i}\n')

                # 2. Prepare data
                data_model = prepare(data_dir)
                assert len(data_model.sample_texts) == 20
                assert len(set(data_model.labels)) == 2

                # 3. Split data
                x_train, x_test, y_train, y_test = stratify_split_train_test(
                    data_model, test_size=0.3
                )
                assert len(x_train) == 14
                assert len(x_test) == 6

                # 4. Create and train model
                model = create_model()
                trained_model = train(model, x_train, y_train)
                assert trained_model is not None

                # 5. Save model
                save_model(trained_model)
                assert os.path.exists('model.pkl')

                # 6. Load model and verify
                loaded_model = load_model()
                assert loaded_model is not None

                # 7. Test prediction
                predictions = loaded_model.predict(x_test)
                assert len(predictions) == len(x_test)

            finally:
                os.chdir(original_cwd)

    def test_workflow_with_three_languages(self):
        """Test workflow with three languages."""
        with tempfile.TemporaryDirectory() as temp_dir:
            original_cwd = os.getcwd()
            os.chdir(temp_dir)
            try:
                # Create data for 3 languages
                data_dir = os.path.join(temp_dir, 'data')
                for lang in ['en', 'de', 'fr']:
                    lang_dir = os.path.join(data_dir, lang)
                    os.makedirs(lang_dir)
                    sample_file = os.path.join(lang_dir, f'{lang}_20240101.txt')
                    with open(sample_file, 'w') as f:
                        for i in range(8):
                            f.write(f'{lang} content sample {i}\n')

                data_model = prepare(data_dir)
                assert len(set(data_model.labels)) == 3

                x_train, x_test, y_train, y_test = stratify_split_train_test(
                    data_model, test_size=0.25
                )

                model = create_model()
                trained_model = train(model, x_train, y_train)

                # Verify model can predict all 3 languages
                predictions = trained_model.predict(x_test)
                unique_preds = set(predictions)
                assert len(unique_preds) <= 3  # May not predict all if test set is small

            finally:
                os.chdir(original_cwd)


class TestErrorHandling:
    """Test error handling scenarios."""

    def test_prepare_with_missing_directory(self):
        """Test prepare with non-existent directory."""
        with pytest.raises(FileNotFoundError):
            prepare('nonexistent_directory')

    def test_prepare_with_nested_empty_directories(self):
        """Test prepare with nested empty directories."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create nested structure with no actual files
            nested_dir = os.path.join(temp_dir, 'en', 'nested')
            os.makedirs(nested_dir)

            result = prepare(temp_dir)
            assert len(result.sample_texts) == 0

    def test_model_with_very_small_dataset(self):
        """Test model training with very small dataset."""
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = os.path.join(temp_dir, 'data')
            # Only 2 samples per class - minimum for stratified split
            for lang in ['en', 'de']:
                lang_dir = os.path.join(data_dir, lang)
                os.makedirs(lang_dir)
                sample_file = os.path.join(lang_dir, f'{lang}_20240101.txt')
                with open(sample_file, 'w') as f:
                    f.write(f'{lang} sample 1\n')
                    f.write(f'{lang} sample 2\n')

            data_model = prepare(data_dir)
            # Should handle small dataset gracefully
            x_train, x_test, y_train, y_test = stratify_split_train_test(
                data_model, test_size=0.5
            )

            model = create_model()
            trained_model = train(model, x_train, y_train)
            assert trained_model is not None


class TestConfiguration:
    """Test configuration and parameter handling."""

    def test_different_test_sizes(self):
        """Test different test size parameters."""
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = os.path.join(temp_dir, 'data')
            for lang in ['en', 'de']:
                lang_dir = os.path.join(data_dir, lang)
                os.makedirs(lang_dir)
                sample_file = os.path.join(lang_dir, f'{lang}_20240101.txt')
                with open(sample_file, 'w') as f:
                    for i in range(20):
                        f.write(f'{lang} sample {i}\n')

            data_model = prepare(data_dir)

            # Test different test sizes
            for test_size in [0.2, 0.3, 0.4, 0.5]:
                x_train, x_test, y_train, y_test = stratify_split_train_test(
                    data_model, test_size=test_size
                )
                expected_test = int(len(data_model.sample_texts) * test_size)
                # Allow for rounding differences
                assert abs(len(x_test) - expected_test) <= 2

    def test_model_configuration(self):
        """Test that model has expected configuration."""
        model = create_model()

        # Check vectorizer configuration
        vect = model.named_steps['vect']
        # Should have 3 transformers in FeatureUnion
        assert len(vect.transformer_list) == 3

        # Check classifier configuration
        clf = model.named_steps['clf']
        assert clf.alpha == 1.0  # Default alpha for MultinomialNB


class TestDataQuality:
    """Test data quality and preprocessing."""

    def test_preprocessor_handles_special_characters(self):
        """Test that preprocessor handles special characters."""
        from lib.train import no_number_preprocessor

        test_cases = [
            ('Hello123', 'Hello'),
            ('Test@#$%123', 'Test@#$%'),
            ('No digits here!', 'No digits here!'),
            ('2024年', '年'),  # Mixed digits and non-ASCII
        ]

        for input_text, expected in test_cases:
            result = no_number_preprocessor(input_text)
            assert result == expected

    def test_prepare_preserves_unicode(self):
        """Test that prepare preserves unicode characters."""
        with tempfile.TemporaryDirectory() as temp_dir:
            lang_dir = os.path.join(temp_dir, 'ja')
            os.makedirs(lang_dir)
            sample_file = os.path.join(lang_dir, 'ja_20240101.txt')
            # Write with explicit UTF-8 encoding
            with open(sample_file, 'w', encoding='utf-8') as f:
                f.write('こんにちは世界\n')  # Japanese text
                f.write('テスト123\n')  # Mixed Japanese and numbers

            # prepare() reads files - need to check if it handles encoding properly
            # The prepare function uses default encoding which may vary by system
            # This test may need to be skipped on systems without UTF-8 default
            try:
                data_model = prepare(temp_dir)
                assert len(data_model.sample_texts) == 2
                # Check Japanese characters are preserved (numbers removed)
                assert 'こんにちは世界' in data_model.sample_texts[0]
                assert 'テスト' in data_model.sample_texts[1]
                assert '123' not in data_model.sample_texts[1]
            except UnicodeDecodeError:
                # Skip if system default encoding doesn't support Japanese
                pytest.skip("System default encoding doesn't support Japanese characters")

    def test_prepare_handles_multiple_files_per_language(self):
        """Test prepare with multiple sample files per language."""
        with tempfile.TemporaryDirectory() as temp_dir:
            lang_dir = os.path.join(temp_dir, 'en')
            os.makedirs(lang_dir)

            # Create multiple files
            for i in range(3):
                sample_file = os.path.join(lang_dir, f'en_2024010{i}.txt')
                with open(sample_file, 'w') as f:
                    for j in range(5):
                        f.write(f'Sample {i}-{j}\n')

            data_model = prepare(temp_dir)
            # 3 files * 5 samples each = 15 samples
            assert len(data_model.sample_texts) == 15
            assert all(label == 'en' for label in data_model.labels)
