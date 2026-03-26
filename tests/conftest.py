# pytest configuration for language classifier tests
import pytest
import os
import sys
import tempfile
from unittest.mock import Mock, patch

# Add the lib directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


@pytest.fixture
def sample_texts():
    """提供多语言样本文本用于测试（仅使用ASCII字符避免编码问题）"""
    return {
        'en': [
            "Hello world, this is a sample text in English.",
            "The quick brown fox jumps over the lazy dog.",
            "Machine learning is fascinating and powerful.",
            "Python is a great programming language.",
            "Data science involves statistics and programming."
        ],
        'de': [
            "Hallo Welt, dies ist ein Beispieltext auf Deutsch.",
            "Der schnelle braune Fuchs springt ueber den faulen Hund.",
            "Maschinelles Lernen ist faszinierend und maechtig.",
            "Python ist eine grossartige Programmiersprache.",
            "Datenwissenschaft beinhaltet Statistik und Programmierung."
        ],
        'fr': [
            "Bonjour le monde, ceci est un texte exemple en francais.",
            "Le rapide renard brun saute par-dessus le chien paresseux.",
            "L'apprentissage automatique est fascinant et puissant.",
            "Python est un excellent langage de programmation.",
            "La science des donnees implique des statistiques et de la programmation."
        ],
        'es': [
            "Hola mundo, este es un texto de ejemplo en espanol.",
            "El rapido zorro marron salta sobre el perro perezoso.",
            "El aprendizaje automatico es fascinante y poderoso.",
            "Python es un gran lenguaje de programacion.",
            "La ciencia de datos involucra estadisticas y programacion."
        ],
        'zh': [
            "Zhong wen ce shi wen ben.",
            "Ji qi xue xi hen you qu.",
            "Python shi yi ge hao yu yan.",
            "Shu ju ke xue hen zhong yao.",
            "Ren gong zhi neng fa zhan hen kuai."
        ],
        'ja': [
            "Nihongo no tesuto desu.",
            "Kikai gakushuu wa tanoshii desu.",
            "Python wa yoi gengo desu.",
            "Deeta saiensu wa juuyou desu.",
            "AI wa seichou ga hayai desu."
        ]
    }


@pytest.fixture
def temp_data_dir():
    """创建临时数据目录"""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


@pytest.fixture
def test_data_dir(temp_data_dir, sample_texts):
    """创建包含测试数据的目录结构"""
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d")
    
    for lang, texts in sample_texts.items():
        lang_dir = os.path.join(temp_data_dir, lang)
        os.makedirs(lang_dir, exist_ok=True)
        file_path = os.path.join(lang_dir, f"{lang}_{timestamp}.txt")
        with open(file_path, 'w', encoding='utf-8') as f:
            for text in texts:
                f.write(text + '\n')
    
    return temp_data_dir


@pytest.fixture
def mock_http_response():
    """模拟HTTP响应"""
    def _mock_response(status=200, data=""):
        mock_resp = Mock()
        mock_resp.status = status
        mock_resp.reason = "OK" if status == 200 else "Error"
        mock_resp.data = data.encode('utf-8') if isinstance(data, str) else data
        return mock_resp
    return _mock_response


@pytest.fixture
def trained_model_path():
    """提供一个临时模型文件路径"""
    with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as f:
        return f.name


@pytest.fixture
def minimal_test_data():
    """最小测试数据集，用于快速测试"""
    return {
        'en': ["Hello world", "Good morning"],
        'de': ["Hallo welt", "Guten morgen"]
    }


@pytest.fixture
def minimal_data_dir(temp_data_dir, minimal_test_data):
    """最小数据目录"""
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d")
    
    for lang, texts in minimal_test_data.items():
        lang_dir = os.path.join(temp_data_dir, lang)
        os.makedirs(lang_dir, exist_ok=True)
        file_path = os.path.join(lang_dir, f"{lang}_{timestamp}.txt")
        with open(file_path, 'w', encoding='utf-8') as f:
            for text in texts:
                f.write(text + '\n')
    
    return temp_data_dir
