import requests
import os

class NLPClient:
    def __init__(self, url="http://127.0.0.1:8000"):
        self.url = url

    def load_texts_from_folder(self, folder_path):

        texts = []
        for filename in os.listdir(folder_path):
            if filename.endswith('.txt'):
                filepath = os.path.join(folder_path, filename)
                with open(filepath, 'r', encoding='utf-8') as f:
                    text = f.read().strip()
                    if text:  # добавляем только непустые
                        texts.append(text)

        return texts

    def tfidf(self, texts):
        response = requests.post(f"{self.url}/tf-idf", json={"texts": texts})
        return response

    def bow(self, texts):
        response = requests.post(f"{self.url}/bag-of-words", json={"texts": texts})
        return response

    def lsa(self, texts, n_components=2):
        response = requests.post(f"{self.url}/lsa", json={"texts": texts, "n_components": n_components})
        return response

    def word2vec(self, texts):
        response = requests.post(f"{self.url}/word2vec", json={"texts": texts})
        return response

    def nltk_tokenize(self, text):
        return self._nltk_operation("tokenize", text)

    def nltk_stem(self, text):
        return self._nltk_operation("stem", text)

    def nltk_lemmatize(self, text):
        return self._nltk_operation("lemmatize", text)

    def nltk_pos_tag(self, text):
        return self._nltk_operation("pos_tag", text)

    def nltk_ner(self, text):
        return self._nltk_operation("ner", text)

    def _nltk_operation(self, operation, text):
        return requests.post(f"{self.url}/text_nltk/{operation}", json={"text": text})

    def print_tfidf_results(self, response, texts):
        if response.status_code == 200:
            data = response.json()
            features = data.get('features', [])
            matrix = data.get('matrix', [])

            print("TF-IDF анализ:")
            print(f"Слова: {features}")
            print("TF-IDF матрица:")
            for i, (text, vector) in enumerate(zip(texts, matrix)):
                print(f"  Док {i + 1}: ", end="")
                for j, val in enumerate(vector):
                    if val > 0:
                        print(f"{features[j]}:{val:.3f} ", end="")
                print()
        else:
            print(f"TF-IDF ошибка: {response.status_code}")

    def print_bow_results(self, response, texts):
        if response.status_code == 200:
            data = response.json()
            vocabulary = data.get('vocabulary', [])
            matrix = data.get('matrix', [])

            print("\nBOW анализ:")
            print(f"Словарь: {vocabulary}")
            print("BOW вектора:")
            for i, (text, vector) in enumerate(zip(texts, matrix)):
                print(f"  Док {i + 1}: {vector}")
                # В виде словаря
                bow_dict = {vocabulary[j]: int(count) for j, count in enumerate(vector) if count > 0}
                print(f"    Словарь: {bow_dict}")
        else:
            print(f"BOW ошибка: {response.status_code}")

    def print_lsa_results(self, response, texts=None):
        if response.status_code == 200:
            data = response.json()

            print("\nLSA анализ:")
            print(f"  Компоненты: {data.get('n_components')}")

            variance = data.get('explained_variance', [])
            if variance:
                variance_formatted = [f"{v:.3f}" for v in variance]
                print(f"  Объясненная дисперсия: [{', '.join(variance_formatted)}]")

                total = data.get('total_variance_explained', sum(variance))
                print(f"  Всего объяснено: {total:.3f} ({total * 100:.1f}%)")

            if 'topics_analysis' in data:
                print(f"\n  Топ-слова по топикам:")
                for topic_info in data['topics_analysis']:
                    topic_num = topic_info.get('topic', 0)
                    top_words = topic_info.get('top_words', [])[:5]
                    if top_words:
                        words = [word for word, _ in top_words]
                        print(f"    Топик {topic_num}: {words}")

            if 'document_topics' in data:
                print(f"\n  Распределение документов:")
                for doc_info in data['document_topics'][:3]:  # первые 3
                    doc_idx = doc_info.get('doc_index', 0)
                    dominant_topic = doc_info.get('dominant_topic', 0)
                    strength = doc_info.get('topic_strength', 0)

                    if texts and doc_idx < len(texts):
                        preview = texts[doc_idx][:20] + "..." if len(texts[doc_idx]) > 20 else texts[doc_idx]
                        print(f"    Документ {doc_idx + 1} ('{preview}'): "
                              f"Топик {dominant_topic} (сила: {strength:.2f})")
                    else:
                        print(f"    Документ {doc_idx + 1}: Топик {dominant_topic} (сила: {strength:.2f})")
        else:
            print(f"LSA ошибка: {response.status_code}")

    def print_word2vec_results(self, response):
        if response.status_code == 200:
            data = response.json()
            print("\n4. Word2Vec:")
            print(f"   Слов в словаре: {data.get('vocabulary_size')}")
            print(f"   Размер вектора: {data.get('vector_size')}")
            print(f"   Обработано слов: {data.get('total_words_processed', 0)}")

            similar = data.get('similar_words_example', {})
            if similar:
                for word, similar_list in similar.items():
                    print(f"   Похожие на '{word}': {similar_list[:3]}")
        else:
            print(f"\nWord2Vec ошибка: {response.status_code}")

    def print_nltk_results(self, texts):
        text = texts[0]

        print("\n5. NLTK операции:")

        # Tokenize
        response = self.nltk_tokenize(text)
        if response.status_code == 200:
            result = response.json().get('result', [])
            print(f"   tokenize: {result[:10]}")

        # Stem
        response = self.nltk_stem(text)
        if response.status_code == 200:
            result = response.json().get('result', [])
            print(f"   stem: {result[:10]}")

        # Lemmatize
        response = self.nltk_lemmatize(text)
        if response.status_code == 200:
            result = response.json().get('result', [])
            print(f"   lemmatize: {result[:10]}")

        # POS Tag
        response = self.nltk_pos_tag(text)
        if response.status_code == 200:
            result = response.json().get('result', [])
            print(f"   pos_tag: {result[:10]}")

        # NER
        response = self.nltk_ner(text)
        if response.status_code == 200:
            result = response.json().get('result', [])
            print(f"   ner: {result}")

    def test_all(self):
        texts = self.load_texts_from_folder("corpus")

        # 1. TF-IDF
        response = self.tfidf(texts)
        self.print_tfidf_results(response, texts)

        # 2. BOW
        response = self.bow(texts)
        self.print_bow_results(response, texts)

        # 3. LSA
        response = self.lsa(texts, n_components=10)
        self.print_lsa_results(response)

        # 4. Word2Vec
        response = self.word2vec(texts)
        self.print_word2vec_results(response)

        # 5. NLTK
        self.print_nltk_results(texts)

if __name__ == "__main__":
    client = NLPClient()
    client.test_all()
