import numpy as np

class TFIDFModel:
    def __init__(self, preprocessor=None):
        self.vocab = {}
        self.idf = None
        self.preprocessor = preprocessor

    def _preprocess(self, text):
        if self.preprocessor:
            return self.preprocessor.tokenize(text, remove_stopwords=True)
        else:
            return text.lower().split()

    def fit(self, texts):
        tokens_list = [self._preprocess(text) for text in texts]

        all_words = sorted(set(word for tokens in tokens_list for word in tokens))
        self.vocab = {word: i for i, word in enumerate(all_words)}

        # Document Frequency (DF)
        doc_count = len(texts)
        df = np.zeros(len(self.vocab))

        for tokens in tokens_list:
            for word in set(tokens):
                if word in self.vocab:
                    df[self.vocab[word]] += 1

        # Inverse Document Frequency (IDF)
        self.idf = np.log(doc_count / (df + 1e-9))

    def transform(self, texts):
        if self.idf is None:
            raise ValueError("Сначала вызовите fit()")

        n_docs = len(texts)
        n_features = len(self.vocab)
        tfidf_matrix = np.zeros((n_docs, n_features))

        for i, text in enumerate(texts):
            tokens = self._preprocess(text)
            total_words = len(tokens)

            if total_words == 0:
                continue

            # Term Frequency (TF)
            word_counts = {}
            for word in tokens:
                if word in self.vocab:
                    word_counts[word] = word_counts.get(word, 0) + 1

            # TF-IDF
            for word, count in word_counts.items():
                idx = self.vocab[word]
                tf = count / total_words
                tfidf_matrix[i, idx] = tf * self.idf[idx]

        return tfidf_matrix

    def fit_transform(self, texts):
        self.fit(texts)
        return self.transform(texts)

    def get_features(self):
        return list(self.vocab.keys())