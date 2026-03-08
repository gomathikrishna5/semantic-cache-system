from sklearn.datasets import fetch_20newsgroups
from sentence_transformers import SentenceTransformer
import numpy as np
import pickle

print("Loading 20 Newsgroups dataset...")

data = fetch_20newsgroups(
    subset='all',
    remove=('headers','footers','quotes')
)

documents = data.data

print("Number of documents:", len(documents))

print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Generating embeddings...")

embeddings = model.encode(
    documents,
    show_progress_bar=True
)

np.save("data/embeddings.npy", embeddings)

with open("data/documents.pkl","wb") as f:
    pickle.dump(documents,f)

print("Embeddings saved successfully!")