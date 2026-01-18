from gensim.models import Word2Vec
from typing import List, Dict, Any
from server.preprocessing.nltk_preprocess import TextProcessor


class Word2VecModel:
    def __init__(self, vector_size=100, window=5, min_count=1, workers=4, preprocessor=None):

        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.workers = workers
        self.model = None

        self.preprocessor = preprocessor

    def _tokenize(self, texts: List[str]) -> List[List[str]]:
        tokenized_texts = []
        for text in texts:
            tokens = self.preprocessor.tokenize(text, remove_stopwords=True)
            tokenized_texts.append(tokens)
        return tokenized_texts

    def fit(self, texts: List[str]) -> None:
        tokenized_texts = self._tokenize(texts)

        self.model = Word2Vec(
            sentences=tokenized_texts,
            vector_size=self.vector_size,
            window=self.window,
            min_count=self.min_count,
            workers=self.workers,
            epochs=10
        )

    def get_word_vectors(self) -> Dict[str, List[float]]:
        if self.model is None:
            return {}

        word_vectors = {}
        for word in self.model.wv.index_to_key:
            word_vectors[word] = self.model.wv[word].tolist()

        return word_vectors

    def get_similar_words(self, word: str, top_n: int = 5) -> List[Dict[str, Any]]:
        if self.model is None or word not in self.model.wv:
            return []

        similar = self.model.wv.most_similar(word, topn=top_n)
        return [{"word": w, "similarity": float(s)} for w, s in similar]

    def fit_transform(self, texts: List[str]) -> Dict[str, Any]:
        self.fit(texts)

        word_vectors = self.get_word_vectors()

        similar_example = {}
        if word_vectors:
            first_word = list(word_vectors.keys())[0]
            similar_example[first_word] = self.get_similar_words(first_word, 3)

        return {
            "word_vectors": word_vectors,
            "vocabulary": list(word_vectors.keys()),
            "vector_size": self.vector_size,
            "similar_words_example": similar_example,
            "model_info": {
                "window": self.window,
                "min_count": self.min_count,
                "total_words": sum(len(text.split()) for text in texts),
                "total_tokens_after_preprocessing": sum(len(tokens) for tokens in self._tokenize(texts))
            }
        }