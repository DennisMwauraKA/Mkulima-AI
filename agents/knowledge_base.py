import os
import pickle
import faiss
from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAISS_DIR = os.path.join(BASE_DIR, "embeddings", "faiss_index")

# Load model and index
model = SentenceTransformer(os.path.join(BASE_DIR, "embeddings", "miniLM_agri_v5"))
index = faiss.read_index(os.path.join(FAISS_DIR, "agriculture_index.faiss"))

# Load answers
with open(os.path.join(FAISS_DIR, "answers.pkl"), "rb") as f:
    answers = pickle.load(f)

def query_knowledge_base(query: str, top_k: int = 3):
    """Retrieve top-k relevant answers for an agriculture query."""
    query_emb = model.encode([query], convert_to_numpy=True)
    distances, indices = index.search(query_emb, top_k)
    return [answers[i] for i in indices[0]]
