import nltk
import sys


def setup_nltk():
    required_packages = [
        ('punkt', 'tokenizers/punkt'),
        ('wordnet', 'corpora/wordnet'),
        ('stopwords', 'corpora/stopwords'),
        ('averaged_perceptron_tagger', 'taggers/averaged_perceptron_tagger'),
        ('maxent_ne_chunker', 'chunkers/maxent_ne_chunker'),
        ('words', 'corpora/words'),
    ]

    for package_name, package_path in required_packages:
        try:
            nltk.data.find(package_path)
            print(f"{package_name}: уже установлен")
        except LookupError:
            print(f"{package_name}: загружается", end="")
            try:
                nltk.download(package_name, quiet=True)
                print("готово")
            except Exception as e:
                print(f"ошибка: {e}")

def ensure_nltk_setup():
    try:
        setup_nltk()
        return True
    except Exception as e:
        print(f"Ошибка настройки NLTK: {e}")
        return False


if __name__ != "__main__":
    ensure_nltk_setup()