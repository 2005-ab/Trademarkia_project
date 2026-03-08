import numpy as np
import pickle

from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize


def train_gmm(embeddings, n_clusters=15):

    # Normalize embeddings (important for cosine similarity space)
    embeddings = normalize(embeddings)

    # Reduce dimensionality for stable clustering
    pca = PCA(n_components=50, random_state=42)

    reduced_embeddings = pca.fit_transform(embeddings)

    print("Reduced embedding shape:", reduced_embeddings.shape)

    # Gaussian Mixture Model for fuzzy clustering
    gmm = GaussianMixture(
        n_components=n_clusters,
        covariance_type="full",
        random_state=42
    )

    gmm.fit(reduced_embeddings)

    probabilities = gmm.predict_proba(reduced_embeddings)

    return gmm, pca, probabilities


if __name__ == "__main__":

    print("Loading embeddings...")

    embeddings = np.load("data/doc_embeddings.npy")

    print("Embeddings shape:", embeddings.shape)

    print("Training Gaussian Mixture Model...")

    gmm, pca, probs = train_gmm(embeddings)

    print("Clustering completed")

    print("Probability matrix shape:", probs.shape)

    print("\nExample fuzzy cluster memberships:")

    for i in range(5):
        print(f"Doc {i} distribution:")
        print(probs[i])

    # Save cluster probabilities
    np.save("data/cluster_probabilities.npy", probs)

    print("Cluster probabilities saved")

    # Save GMM model
    with open("data/gmm_model.pkl", "wb") as f:
        pickle.dump(gmm, f)

    print("GMM model saved")

    # Save PCA model
    with open("data/pca_model.pkl", "wb") as f:
        pickle.dump(pca, f)

    print("PCA model saved")