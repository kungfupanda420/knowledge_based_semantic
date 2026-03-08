import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "knowledge.db")
FAISS_INDEX_PATH = os.path.join(BASE_DIR, "faiss.index")
EMBEDDING_MODEL = "all-MiniLM-L6-v2"       # 384-dim embeddings
QA_MODEL = "Qwen/Qwen2-1.5B-Instruct"          # generative model
CHUNK_SIZE = 500                            # characters per chunk
CHUNK_OVERLAP = 50