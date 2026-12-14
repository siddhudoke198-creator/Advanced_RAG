from fastapi import FastAPI
from pydantic import BaseModel
from src.rag_chain import rag_chain

app = FastAPI(title="Advanced RAG API")


class QuestionRequest(BaseModel):
    question: str


@app.get("/")
def home():
    return {"message": "Advanced RAG API is running!"}


@app.post("/ask")
def ask_question(request: QuestionRequest):
    answer = rag_chain(request.question)

    return {
        "question": request.question,
        "answer": answer
    }