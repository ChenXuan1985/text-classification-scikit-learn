"""Pytest configuration and shared fixtures."""

import os
import tempfile
import pytest


@pytest.fixture
def temp_data_dir():
    """Create a temporary directory with sample data structure."""
    with tempfile.TemporaryDirectory() as temp_dir:
        # Create sample data for 2 languages
        for lang in ['en', 'de']:
            lang_dir = os.path.join(temp_dir, lang)
            os.makedirs(lang_dir)
            sample_file = os.path.join(lang_dir, f'{lang}_20240101.txt')
            with open(sample_file, 'w') as f:
                for i in range(10):
                    f.write(f'{lang} sample text content {i}\n')
        yield temp_dir


@pytest.fixture
def empty_temp_dir():
    """Create an empty temporary directory."""
    with tempfile.TemporaryDirectory() as temp_dir:
        yield temp_dir


@pytest.fixture
def temp_language_file():
    """Create a temporary language codes file."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        f.write('en;English\n')
        f.write('de;German\n')
        f.write('fr;French\n')
        temp_path = f.name
    yield temp_path
    os.unlink(temp_path)
