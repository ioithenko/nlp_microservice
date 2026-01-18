import numpy as np


class BOWModel:
    def __init__(self, preprocessor=None):
        self.preprocessor = preprocessor

    def fit_transform(self, texts):
        if self.preprocessor:
            tokens_list = [self.preprocessor.tokenize(text, remove_stopwords=True)
                           for text in texts]
        else:
            tokens_list = [text.lower().split() for text in texts]

        all_words = sorted(set(word for tokens in tokens_list for word in tokens))
        word_to_idx = {w: i for i, w in enumerate(all_words)}

        matrix = np.zeros((len(texts), len(all_words)), dtype=int)

        for i, tokens in enumerate(tokens_list):
            for word in tokens:
                if word in word_to_idx:
                    matrix[i, word_to_idx[word]] += 1

        return matrix, all_words