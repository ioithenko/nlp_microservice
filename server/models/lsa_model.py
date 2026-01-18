from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np


class LSAModel:
    def fit_transform(self, texts, n_components=2):
        vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words='english'
        )

        tfidf = vectorizer.fit_transform(texts)
        feature_names = vectorizer.get_feature_names_out()

        # SVD (Latent Semantic Analysis)
        svd = TruncatedSVD(
            n_components=n_components,
            random_state=42,
            algorithm='randomized',
            n_iter=10
        )

        lsa_matrix = svd.fit_transform(tfidf)
        components = svd.components_

        # Объясненная дисперсия
        explained_variance = svd.explained_variance_ratio_
        explained_variance_cumulative = np.cumsum(explained_variance)

        # Топ-слова для каждой компоненты
        top_words_per_topic = []
        for i, component in enumerate(components):
            top_indices = component.argsort()[::-1][:10]  # топ-10 слов
            top_words = [(feature_names[idx], component[idx])
                         for idx in top_indices]
            top_words_per_topic.append({
                'topic': i,
                'top_words': top_words
            })

        # Документ-топик матрица (какой документ к какому топику относится)
        document_topic_distribution = []
        for i, doc_vector in enumerate(lsa_matrix):
            dominant_topic = np.argmax(doc_vector)
            topic_strength = doc_vector[dominant_topic]
            document_topic_distribution.append({
                'doc_index': i,
                'dominant_topic': int(dominant_topic),
                'topic_strength': float(topic_strength),
                'topic_distribution': doc_vector.tolist()
            })

        return {
            'lsa_matrix': lsa_matrix.tolist(),
            'explained_variance': explained_variance.tolist(),
            'explained_variance_cumulative': explained_variance_cumulative.tolist(),
            'components': components.tolist(),
            'feature_names': feature_names.tolist(),
            'top_words_per_topic': top_words_per_topic,
            'document_topic_distribution': document_topic_distribution,
            'total_variance_explained': float(explained_variance_cumulative[-1]),
            'n_components': n_components,
            'total_documents': len(texts),
            'total_features': len(feature_names)
        }