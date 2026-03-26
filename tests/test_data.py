import pytest
import os
import tempfile
import shutil
from unittest.mock import patch, MagicMock
from urllib3.exceptions import MaxRetryError


class TestGetLanguagesFromFile:
    
    def test_get_languages_from_file_success(self, sample_lang_file):
        from lib.data import get_languages_from_file
        
        languages = get_languages_from_file(sample_lang_file)
        
        assert isinstance(languages, list)
        assert len(languages) == 3
        assert "en" in languages
        assert "de" in languages
        assert "zh" in languages
    
    def test_get_languages_from_file_with_semicolon(self, temp_dir):
        lang_file = os.path.join(temp_dir, "lang_with_semicolon.csv")
        with open(lang_file, 'w', encoding='utf-8') as f:
            f.write("en;English\n")
            f.write("de;German\n")
            f.write("zh;Chinese\n")
        
        from lib.data import get_languages_from_file
        languages = get_languages_from_file(lang_file)
        
        assert languages == ["en", "de", "zh"]
    
    def test_get_languages_from_file_empty(self, temp_dir):
        lang_file = os.path.join(temp_dir, "empty_lang.csv")
        with open(lang_file, 'w', encoding='utf-8') as f:
            f.write("")
        
        from lib.data import get_languages_from_file
        languages = get_languages_from_file(lang_file)
        
        assert languages == []
    
    def test_get_languages_from_file_not_found(self):
        from lib.data import get_languages_from_file
        
        with pytest.raises(FileNotFoundError):
            get_languages_from_file("/nonexistent/path/file.csv")
    
    def test_get_languages_from_file_with_whitespace(self, temp_dir):
        lang_file = os.path.join(temp_dir, "lang_whitespace.csv")
        with open(lang_file, 'w', encoding='utf-8') as f:
            f.write("  en  ;English\n")
            f.write("\tde\t;German\n")
        
        from lib.data import get_languages_from_file
        languages = get_languages_from_file(lang_file)
        
        assert "en" in languages[0]
        assert "de" in languages[1]


class TestDownload:
    
    def test_download_creates_output_directory(self, temp_dir, sample_lang_file):
        from lib.data import download
        
        out_dir = os.path.join(temp_dir, "output")
        
        with patch('lib.data.PoolManager') as mock_pool:
            mock_http = MagicMock()
            mock_pool.return_value = mock_http
            
            mock_response = MagicMock()
            mock_response.status = 200
            mock_response.data = b'{"extract": "Sample text content"}'
            mock_http.request.return_value = mock_response
            
            download(sample_lang_file, out_dir, no_samples=2)
        
        assert os.path.exists(out_dir)
    
    def test_download_creates_language_subdirectories(self, temp_dir, sample_lang_file):
        from lib.data import download
        
        out_dir = os.path.join(temp_dir, "output")
        
        with patch('lib.data.PoolManager') as mock_pool:
            mock_http = MagicMock()
            mock_pool.return_value = mock_http
            
            mock_response = MagicMock()
            mock_response.status = 200
            mock_response.data = b'{"extract": "Sample text"}'
            mock_http.request.return_value = mock_response
            
            download(sample_lang_file, out_dir, no_samples=2)
        
        assert os.path.exists(os.path.join(out_dir, "en"))
        assert os.path.exists(os.path.join(out_dir, "de"))
        assert os.path.exists(os.path.join(out_dir, "zh"))
    
    def test_download_writes_text_to_files(self, temp_dir, sample_lang_file):
        from lib.data import download
        
        out_dir = os.path.join(temp_dir, "output")
        
        with patch('lib.data.PoolManager') as mock_pool:
            mock_http = MagicMock()
            mock_pool.return_value = mock_http
            
            mock_response = MagicMock()
            mock_response.status = 200
            mock_response.data = b'{"extract": "Test content for download"}'
            mock_http.request.return_value = mock_response
            
            download(sample_lang_file, out_dir, no_samples=2)
        
        en_files = os.listdir(os.path.join(out_dir, "en"))
        assert len(en_files) >= 1
        
        with open(os.path.join(out_dir, "en", en_files[0]), 'r', encoding='utf-8') as f:
            content = f.read()
            assert "Test content for download" in content
    
    def test_download_handles_missing_extract_field(self, temp_dir, sample_lang_file):
        from lib.data import download
        
        out_dir = os.path.join(temp_dir, "output")
        
        with patch('lib.data.PoolManager') as mock_pool:
            mock_http = MagicMock()
            mock_pool.return_value = mock_http
            
            mock_response = MagicMock()
            mock_response.status = 200
            mock_response.data = b'{"title": "No extract field"}'
            mock_http.request.return_value = mock_response
            
            download(sample_lang_file, out_dir, no_samples=2)
        
        assert not os.path.exists(os.path.join(out_dir, "en"))
    
    def test_download_handles_http_error(self, temp_dir, sample_lang_file):
        from lib.data import download
        
        out_dir = os.path.join(temp_dir, "output")
        
        with patch('lib.data.PoolManager') as mock_pool:
            mock_http = MagicMock()
            mock_pool.return_value = mock_http
            
            mock_response = MagicMock()
            mock_response.status = 404
            mock_response.reason = "Not Found"
            mock_response.data = b'{"extract": "test"}'
            mock_http.request.return_value = mock_response
            
            download(sample_lang_file, out_dir, no_samples=2)
        
        assert os.path.exists(out_dir)
    
    def test_download_handles_max_retry_error(self, temp_dir):
        lang_file = os.path.join(temp_dir, "retry_lang.csv")
        with open(lang_file, 'w', encoding='utf-8') as f:
            f.write("xx\n")
        
        out_dir = os.path.join(temp_dir, "output")
        
        with patch('lib.data.PoolManager') as mock_pool:
            mock_http = MagicMock()
            mock_pool.return_value = mock_http
            
            mock_http.request.side_effect = MaxRetryError(None, "test url")
            
            from lib.data import download
            download(lang_file, out_dir, no_samples=2)
        
        assert not os.path.exists(os.path.join(out_dir, "xx"))
    
    def test_download_strips_newlines_from_text(self, temp_dir, sample_lang_file):
        from lib.data import download
        
        out_dir = os.path.join(temp_dir, "output")
        
        with patch('lib.data.PoolManager') as mock_pool:
            mock_http = MagicMock()
            mock_pool.return_value = mock_http
            
            mock_response = MagicMock()
            mock_response.status = 200
            mock_response.data = b'{"extract": "Line1\\nLine2\\nLine3"}'
            mock_http.request.return_value = mock_response
            
            download(sample_lang_file, out_dir, no_samples=2)
        
        en_files = os.listdir(os.path.join(out_dir, "en"))
        with open(os.path.join(out_dir, "en", en_files[0]), 'r', encoding='utf-8') as f:
            content = f.read()
            assert "\n" not in content.strip() or " " in content


class TestDownloadIntegration:
    
    def test_download_with_real_iso_file(self, temp_dir):
        iso_file = os.path.join(os.path.dirname(os.path.dirname(__file__)), "iso-639-1.csv")
        
        if not os.path.exists(iso_file):
            pytest.skip("iso-639-1.csv not found")
        
        from lib.data import get_languages_from_file
        languages = get_languages_from_file(iso_file)
        
        assert len(languages) == 6
        assert "en" in languages
        assert "de" in languages
        assert "zh" in languages
