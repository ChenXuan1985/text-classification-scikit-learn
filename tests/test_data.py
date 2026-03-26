"""Tests for data preparation and loading logic."""

import os
import tempfile
import pytest
from lib.data import get_languages_from_file


class TestGetLanguagesFromFile:
    """Test get_languages_from_file function."""

    def test_reads_single_language(self):
        """Test reading a file with single language."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write('en\n')
            temp_path = f.name

        try:
            result = get_languages_from_file(temp_path)
            assert result == ['en']
        finally:
            os.unlink(temp_path)

    def test_reads_multiple_languages(self):
        """Test reading a file with multiple languages."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write('en\n')
            f.write('de\n')
            f.write('fr\n')
            temp_path = f.name

        try:
            result = get_languages_from_file(temp_path)
            assert result == ['en', 'de', 'fr']
        finally:
            os.unlink(temp_path)

    def test_handles_semicolon_separator(self):
        """Test reading a file with semicolon separator."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write('en;English\n')
            f.write('de;German\n')
            temp_path = f.name

        try:
            result = get_languages_from_file(temp_path)
            assert result == ['en', 'de']
        finally:
            os.unlink(temp_path)

    def test_strips_whitespace(self):
        """Test that whitespace is stripped from language codes."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write('  en  ; English \n')
            f.write('  de  ; German \n')
            temp_path = f.name

        try:
            result = get_languages_from_file(temp_path)
            assert result == ['en', 'de']
        finally:
            os.unlink(temp_path)

    def test_handles_empty_lines(self):
        """Test handling of empty lines in file."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write('en\n')
            f.write('\n')
            f.write('de\n')
            temp_path = f.name

        try:
            result = get_languages_from_file(temp_path)
            # Empty line creates an empty string entry
            assert 'en' in result
            assert 'de' in result
        finally:
            os.unlink(temp_path)

    def test_file_not_found_raises_error(self):
        """Test that non-existent file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            get_languages_from_file('nonexistent_file.csv')


class TestRealLanguageFile:
    """Test with the actual iso-639-1.csv file."""

    def test_real_language_file_exists(self):
        """Test that the real language file exists and is readable."""
        assert os.path.exists('iso-639-1.csv')

    def test_real_language_file_content(self):
        """Test reading the actual language file."""
        result = get_languages_from_file('iso-639-1.csv')
        # Expected languages: de, en, fr, ja, es, zh
        expected = ['de', 'en', 'fr', 'ja', 'es', 'zh']
        assert result == expected
