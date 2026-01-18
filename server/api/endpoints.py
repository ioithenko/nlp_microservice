from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Optional

from server.models.tfidf_model import TFIDFModel
from server.models.bow_model import BOWModel
from server.models.lsa_model import LSAModel
from server.models.word2vec_model import Word2VecModel
from server.preprocessing.nltk_preprocess import TextProcessor

router = APIRouter()

text_processor = TextProcessor()
tfidf_model = TFIDFModel(preprocessor=text_processor)
bow_model = BOWModel(preprocessor=text_processor)
lsa_model = LSAModel()
word2vec_model = Word2VecModel(preprocessor=text_processor)



class TextsRequest(BaseModel):
    texts: List[str]
    n_components: Optional[int] = 2  # для LSA

class TextRequest(BaseModel):
    text: str

@router.post("/tf-idf")
async def tfidf(data: TextsRequest):
    if not data.texts:
        raise HTTPException(400, "Нет текстов")

    tfidf_model.fit(data.texts)
    matrix = tfidf_model.transform(data.texts)

    return {
        "matrix": matrix.tolist(),
        "features": list(tfidf_model.vocab.keys())
    }

@router.post("/bag-of-words")
async def bow_endpoint(request: TextsRequest):
    if not request.texts:
        raise HTTPException(400, "Список текстов пуст")

    matrix, vocab = bow_model.fit_transform(request.texts)

    return {
        "matrix": matrix.tolist(),
        "vocabulary": vocab,
        "shape": matrix.shape
    }


@router.post("/lsa")
async def lsa_endpoint(request: TextsRequest):
    if len(request.texts) < 2:
        raise HTTPException(400, "Нужно минимум 2 текста")

    try:
        model = LSAModel()
        result = model.fit_transform(
            request.texts,
            n_components=request.n_components
        )

        response = {
            "success": True,
            "lsa_matrix": result['lsa_matrix'],
            "explained_variance": result['explained_variance'],
            "total_variance_explained": result['total_variance_explained'],
            "n_components": result['n_components'],
            "topics_analysis": result['top_words_per_topic'],
            "document_topics": result['document_topic_distribution'][:5],  # первые 5 документов
            "statistics": {
                "total_documents": result['total_documents'],
                "total_features": result['total_features'],
                "variance_per_component": result['explained_variance']
            }
        }

        return response

    except Exception as e:
        raise HTTPException(500, f"LSA ошибка: {str(e)}")


@router.post("/word2vec")
async def word2vec_endpoint(request: TextsRequest):
    if not request.texts:
        raise HTTPException(400, "Нет текстов")

    try:
        print(f"Word2Vec запрос: {len(request.texts)} текстов")

        result = word2vec_model.fit_transform(request.texts)

        sample_vectors = {
            word: result["word_vectors"][word]
            for word in list(result["word_vectors"].keys())[:5]
        }

        return {
            "success": True,
            "vocabulary_size": len(result["vocabulary"]),
            "vector_size": result["vector_size"],
            "sample_vectors": sample_vectors,
            "similar_words_example": result["similar_words_example"],
            "total_words_processed": result["model_info"]["total_words"]
        }

    except Exception as e:
        print(f"Word2Vec ошибка: {e}")
        raise HTTPException(500, f"Word2Vec ошибка: {str(e)}")

@router.post("/text_nltk/{operation}")
async def nltk_endpoint(operation: str, request: TextRequest):
    operations = {
        "tokenize": text_processor.tokenize,
        "stem": text_processor.stem,
        "lemmatize": text_processor.lemmatize,
        "pos_tag": text_processor.pos_tag,
        "ner": text_processor.ner
    }

    if operation not in operations:
        raise HTTPException(400, f"Доступные операции: {list(operations.keys())}")

    result = operations[operation](request.text)

    return {
        "operation": operation,
        "text": request.text,
        "result": result
    }

# Информационный эндпоинт
@router.get("/")
async def root():
    return {
        "message": "NLP Микросервис",
        "endpoints": [
            {"method": "POST", "path": "/tf-idf", "desc": "TF-IDF матрица"},
            {"method": "POST", "path": "/bag-of-words", "desc": "Bag-of-Words матрица"},
            {"method": "POST", "path": "/lsa", "desc": "LSA анализ"},
            {"method": "POST", "path": "/word2vec", "desc": "Word2Vec"},
            {"method": "POST", "path": "/text_nltk/{operation}", "desc": "NLTK операции"}
        ]
    }