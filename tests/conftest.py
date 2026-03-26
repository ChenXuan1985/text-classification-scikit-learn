import pytest
import os
import tempfile
import shutil
import pickle
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion


@pytest.fixture
def temp_dir():
    d = tempfile.mkdtemp()
    yield d
    shutil.rmtree(d)


@pytest.fixture
def sample_lang_file(temp_dir):
    lang_file = os.path.join(temp_dir, "test_langs.csv")
    with open(lang_file, 'w', encoding='utf-8') as f:
        f.write("en\n")
        f.write("de\n")
        f.write("zh\n")
    return lang_file


@pytest.fixture
def sample_data_dir(temp_dir):
    data_dir = os.path.join(temp_dir, "sample_data")
    os.makedirs(data_dir, exist_ok=True)
    
    en_dir = os.path.join(data_dir, "en")
    de_dir = os.path.join(data_dir, "de")
    fr_dir = os.path.join(data_dir, "fr")
    
    os.makedirs(en_dir, exist_ok=True)
    os.makedirs(de_dir, exist_ok=True)
    os.makedirs(fr_dir, exist_ok=True)
    
    with open(os.path.join(en_dir, "en_20240101.txt"), 'w', encoding='utf-8') as f:
        f.write("This is an English text sample for testing purposes.\n")
        f.write("Another English sentence here.\n")
    
    with open(os.path.join(de_dir, "de_20240101.txt"), 'w', encoding='utf-8') as f:
        f.write("Dies ist ein deutscher Text zum Testen.\n")
        f.write("Ein weiterer deutscher Satz.\n")
    
    with open(os.path.join(fr_dir, "fr_20240101.txt"), 'w', encoding='utf-8') as f:
        f.write("Ceci est un exemple de texte francais pour les tests.\n")
        f.write("Une autre phrase en francais.\n")
    
    return data_dir


@pytest.fixture
def sample_model(temp_dir):
    vec_word = TfidfVectorizer(analyzer='word', ngram_range=(1, 2), lowercase=True)
    vec_char = TfidfVectorizer(analyzer='char', ngram_range=(1, 2), lowercase=True)
    union = FeatureUnion([("vec_word", vec_word), ("vec_char", vec_char)])
    pipeline = Pipeline([('vect', union), ('clf', MultinomialNB(alpha=1.0))])
    
    texts = [
        "This is English text",
        "Das ist deutscher Text",
        "Ceci est un texte francais",
        "Another English sentence",
        "Ein weiterer deutscher Satz",
        "Une autre phrase en francais"
    ]
    labels = ["en", "de", "fr", "en", "de", "fr"]
    pipeline.fit(texts, labels)
    
    model_path = os.path.join(temp_dir, "model.pkl")
    with open(model_path, 'wb') as f:
        pickle.dump(pipeline, f)
    
    return model_path


@pytest.fixture
def empty_data_dir(temp_dir):
    empty_dir = os.path.join(temp_dir, "empty_data")
    os.makedirs(empty_dir, exist_ok=True)
    return empty_dir
