import numpy as np
import faiss

print("Loading embeddings...")

embeddings = np.load("data/embeddings.npy")

print("Embedding shape:", embeddings.shape)

dimension = embeddings.shape[1]

print("Creating FAISS index...")

index = faiss.IndexFlatL2(dimension)

index.add(embeddings)

faiss.write_index(index, "data/faiss.index")

print("FAISS index created successfully!")