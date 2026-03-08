from fastapi import FastAPI, UploadFile, File, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
import io
from typing import List

import database, models, schemas
from document_processor import extract_text_from_pdf, extract_text_from_txt, chunk_text as split_into_text
from embeddings import generate_embeddings
from faiss_index import faiss_index
from qa_chain import generate_answer
import config

# create tables
models.Base.metadata.create_all(bind=database.engine)

app = FastAPI(title="Mini AI Knowledge Base API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Dependency to get DB session
def get_db():
    db = database.SessionLocal()
    try:
        yield db
    finally:
        db.close()

@app.post("/upload", response_model=schemas.DocumentUploadResponse)
async def upload_document(file: UploadFile = File(...), db: Session = Depends(get_db)):
    # Validate file type
    if file.content_type not in ["text/plain", "application/pdf"]:
        raise HTTPException(400, "Only TXT or PDF files are allowed")

    contents = await file.read()
    # Extract text
    if file.content_type == "application/pdf":
        text = extract_text_from_pdf(io.BytesIO(contents))
    else:
        text = extract_text_from_txt(contents)

    if not text.strip():
        raise HTTPException(400, "No text could be extracted from the file")

    # Save document metadata
    doc = models.Document(filename=file.filename, content=text)
    db.add(doc)
    db.commit()
    db.refresh(doc)

    # Chunk the text
    chunks = split_into_text(text)

    # Save chunks to DB
    db_chunks = []
    for idx, chunk_text in enumerate(chunks):
        db_chunk = models.Chunk(document_id=doc.id, chunk_index=idx, text=chunk_text)
        db.add(db_chunk)
        db_chunks.append(db_chunk)
    db.commit()

    # Generate embeddings for all chunks
    chunk_texts = [c.text for c in db_chunks]
    embeddings = generate_embeddings(chunk_texts)

    # Add to FAISS index with chunk ids (document_id, chunk_index)
    chunk_ids = [(c.document_id, c.chunk_index) for c in db_chunks]
    faiss_index.add_embeddings(embeddings, chunk_ids)

    return {"id": doc.id, "filename": doc.filename, "upload_time": doc.upload_time}

@app.post("/ask", response_model=schemas.AnswerResponse)
async def ask_question(request: schemas.QuestionRequest, db: Session = Depends(get_db)):
    # Generate embedding for question
    question_emb = generate_embeddings([request.question])[0]

    # Search FAISS
    results = faiss_index.search(question_emb, top_k=request.top_k)

    if not results:
        return {"answer": "No relevant documents found.", "sources": []}

    # Retrieve chunk texts from DB
    chunk_ids = [r[0] for r in results]  # each is (doc_id, chunk_index)
    # Build query to fetch chunks by document_id and chunk_index
    # We'll use a simple loop for clarity (could be optimized with ORM)
    chunk_texts = []
    # print("hi")
    # print(chunk_texts)
    for doc_id, idx in chunk_ids:
        chunk = db.query(models.Chunk).filter_by(document_id=doc_id, chunk_index=idx).first()
        if chunk:
            chunk_texts.append(chunk.text)
        

    # Generate answer
    answer = generate_answer(request.question, chunk_texts)

    return {"answer": answer, "sources": chunk_texts}

@app.get("/documents", response_model=List[schemas.DocumentUploadResponse])
async def list_documents(db: Session = Depends(get_db)):
    docs = db.query(models.Document).all()
    return docs

@app.on_event("shutdown")
def shutdown_event():
    faiss_index.save()