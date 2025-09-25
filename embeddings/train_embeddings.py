import os
import pandas as pd
import pickle
import faiss
from sentence_transformers import SentenceTransformer

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_CSV = os.path.join(BASE_DIR, "data", "agriculture_data.csv")
FAISS_DIR = os.path.join(BASE_DIR, "embeddings", "faiss_index")
os.makedirs(FAISS_DIR, exist_ok=True)

# Load Q&A
df = pd.read_csv(DATA_CSV)
questions = df["question"].tolist()
answers = df["answer"].tolist()

# Load fine-tuned MiniLM
model = SentenceTransformer(os.path.join(BASE_DIR, "embeddings", "miniLM_agri_v5"))

# Encode questions
embeddings = model.encode(questions, show_progress_bar=True, convert_to_numpy=True)

# Build FAISS index
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

# Save FAISS index and answers mapping
faiss.write_index(index, os.path.join(FAISS_DIR, "agriculture_index.faiss"))
with open(os.path.join(FAISS_DIR, "answers.pkl"), "wb") as f:
    pickle.dump(answers, f)

print(" FAISS index built and saved at:", FAISS_DIR)
