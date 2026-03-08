import faiss
import numpy as np
from config import FAISS_INDEX_PATH
import pickle
import os

class FAISSWrapper:
    def __init__(self, dimension=384):
        self.dimension = dimension
        self.index = None
        self.chunk_ids = []          # list of (doc_id, chunk_index) or chunk_id
        self.load()

    def load(self):
        if os.path.exists(FAISS_INDEX_PATH):
            self.index = faiss.read_index(FAISS_INDEX_PATH)
            # load associated chunk ids
            if os.path.exists(FAISS_INDEX_PATH + ".meta"):
                with open(FAISS_INDEX_PATH + ".meta", "rb") as f:
                    self.chunk_ids = pickle.load(f)
        else:
            self.index = faiss.IndexFlatL2(self.dimension)

    def save(self):
        faiss.write_index(self.index, FAISS_INDEX_PATH)
        with open(FAISS_INDEX_PATH + ".meta", "wb") as f:
            pickle.dump(self.chunk_ids, f)

    def add_embeddings(self, embeddings, chunk_ids):
        embeddings = np.array(embeddings).astype('float32')
        self.index.add(embeddings)
        self.chunk_ids.extend(chunk_ids)
        self.save()

    def search(self, query_embedding, top_k=5):
        query_embedding = np.array([query_embedding]).astype('float32')
        distances, indices = self.index.search(query_embedding, top_k)
        results = []
        for i, idx in enumerate(indices[0]):
            if idx < len(self.chunk_ids):
                chunk_id = self.chunk_ids[idx]
                results.append((chunk_id, distances[0][i]))
        return results

# global instance
faiss_index = FAISSWrapper()