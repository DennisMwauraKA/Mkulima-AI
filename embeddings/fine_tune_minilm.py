import os
import pandas as pd
from torch.utils.data import DataLoader
from sentence_transformers import SentenceTransformer, InputExample, losses

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_CSV = os.path.join(BASE_DIR, "data", "agriculture_pairs.csv")
SAVE_PATH = os.path.join(BASE_DIR, "embeddings", "miniLM_agri_v5")

# Load pre-trained MiniLM
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Load training data
df = pd.read_csv(TRAIN_CSV)
train_examples = [InputExample(texts=[row["text_a"], row["text_b"]], label=float(row["label"]))
                  for _, row in df.iterrows()]

# DataLoader
train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=4)

# Loss function
train_loss = losses.CosineSimilarityLoss(model)

# Fine-tune (CPU-friendly)
model.fit(
    train_objectives=[(train_dataloader, train_loss)],
    epochs=1,          # increase if more data
    show_progress_bar=True
)

# Save fine-tuned model
model.save(SAVE_PATH)
print(" MiniLM fine-tuned for agriculture and saved at:", SAVE_PATH)
