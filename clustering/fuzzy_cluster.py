import numpy as np
import pickle
from sklearn.mixture import GaussianMixture

print("Loading embeddings...")

embeddings = np.load("data/embeddings.npy")

print("Embeddings shape:", embeddings.shape)

# number of clusters
n_clusters = 20

print("Training Gaussian Mixture Model...")

gmm = GaussianMixture(
    n_components=n_clusters,
    covariance_type="tied",
    random_state=42
)

gmm.fit(embeddings)

print("Generating cluster probabilities...")

cluster_probs = gmm.predict_proba(embeddings)

# save probabilities
np.save("data/cluster_probabilities.npy", cluster_probs)

# save trained model
with open("data/gmm_model.pkl","wb") as f:
    pickle.dump(gmm,f)

print("Fuzzy clustering completed successfully!")