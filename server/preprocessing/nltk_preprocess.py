import re
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk import pos_tag, ne_chunk
from nltk.corpus import wordnet, stopwords
import string


def _clean_text(text: str, remove_punctuation=True, remove_numbers=False, min_word_length=2):
    if not isinstance(text, str):
        return ""

    text = ' '.join(text.split())

    text = text.lower()

    if remove_punctuation:
        text = text.translate(str.maketrans('', '', string.punctuation))

    if remove_numbers:
        text = re.sub(r'\d+', '', text)

    text = re.sub(r'[^\w\s]', '', text)

    text = re.sub(r'\s+', ' ', text).strip()

    return text


class TextProcessor:
    def __init__(self, clean_options=None):
        from ..utils.nltk_downloader import ensure_nltk_setup
        ensure_nltk_setup()

        self.stemmer = PorterStemmer()
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        self.punctuation = set(string.punctuation)

        # Настройки очистки
        self.clean_options = clean_options or {
            'remove_punctuation': True,
            'remove_numbers': True,
            'min_word_length': 2,
            'remove_stopwords': True
        }

    def _clean_text(self, text: str):
        return _clean_text(
            text,
            remove_punctuation=self.clean_options.get('remove_punctuation', True),
            remove_numbers=self.clean_options.get('remove_numbers', True),
            min_word_length=self.clean_options.get('min_word_length', 2)
        )

    def tokenize(self, text: str, clean=True, remove_stopwords=True):
        if clean:
            text = self._clean_text(text)

        tokens = word_tokenize(text)

        if remove_stopwords and self.clean_options.get('remove_stopwords', True):
            tokens = [token for token in tokens if token.lower() not in self.stop_words]

        min_len = self.clean_options.get('min_word_length', 2)
        tokens = [token for token in tokens if len(token) >= min_len]

        return tokens

    def stem(self, text: str):
        tokens = self.tokenize(text, clean=True)
        stems = [self.stemmer.stem(token) for token in tokens]
        return stems

    def lemmatize(self, text: str):
        tokens = self.tokenize(text, clean=True)

        def get_wordnet_pos(tag):
            if tag.startswith('J'):
                return wordnet.ADJ
            elif tag.startswith('V'):
                return wordnet.VERB
            elif tag.startswith('N'):
                return wordnet.NOUN
            elif tag.startswith('R'):
                return wordnet.ADV
            else:
                return wordnet.NOUN

        pos_tags = pos_tag(tokens)
        lemmas = []

        for token, tag in pos_tags:
            pos = get_wordnet_pos(tag)
            lemma = self.lemmatizer.lemmatize(token, pos=pos)
            lemmas.append(lemma)

        return lemmas

    def pos_tag(self, text: str, clean=True):
        if clean:
            text = self._clean_text(text)
        tokens = word_tokenize(text)
        tagged = pos_tag(tokens)
        return tagged

    def ner(self, text: str, clean=False):
        # NER - лучше без очистки, т.к. имена и названия могут содержать пунктуацию и цифры
        if clean:
            text = self._clean_text(text)
        tokens = word_tokenize(text)
        tagged = pos_tag(tokens)
        ner_tree = ne_chunk(tagged)

        entities = []
        for chunk in ner_tree:
            if hasattr(chunk, 'label'):
                entity_text = ' '.join(c[0] for c in chunk)
                entity_type = chunk.label()
                entities.append((entity_text, entity_type))

        return entities