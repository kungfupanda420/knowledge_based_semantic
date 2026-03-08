from pydantic import BaseModel
from datetime import datetime

class DocumentUploadResponse(BaseModel):
    id: int
    filename: str
    upload_time: datetime

class QuestionRequest(BaseModel):
    question: str
    top_k: int = 10

class AnswerResponse(BaseModel):
    answer: str
    sources: list[str]   # list of chunk texts used