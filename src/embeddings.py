from sentence_transformers import SentenceTransformer
from load_data import load_newsgroups
import numpy as np


DATA_PATH = "data/20_newsgroups"


def create_embeddings():

    documents, labels = load_newsgroups(DATA_PATH)

    model = SentenceTransformer("all-MiniLM-L6-v2")

    embeddings = model.encode(
        documents,
        show_progress_bar=True
    )

    np.save("data/doc_embeddings.npy", embeddings)

    return embeddings, documents, labels


if __name__ == "__main__":

    embeddings, docs, labels = create_embeddings()

    print("Embedding shape:", embeddings.shape)