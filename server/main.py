from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from server.api.endpoints import router

app = FastAPI(
    title="NLP Microservice",
    description="Микросервис для обработки текстов с методами NLP",
    debug=True
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)

@app.get("/")
async def root():
    return {
        "message": "Добро пожаловать в NLP микросервис!",
        "endpoints": {
            "tf_idf": "/tf-idf",
            "bag_of_words": "/bag-of-words",
            "lsa": "/lsa",
            "word2vec": "/word2vec",
            "text_processing": "/text_nltk/{operation}"
        }
    }