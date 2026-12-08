import re
import chromadb

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from config import (
    CHROMA_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    TOP_K,
    VECTOR_WEIGHT,
    BM25_WEIGHT
)

print("Loading Hybrid RAG retriever...")

# Connect to existing ChromaDB
client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)

collection = client.get_collection(
    name=COLLECTION_NAME,
    embedding_function=None
)

# Load embedding model
model = SentenceTransformer(
    EMBEDDING_MODEL,
    device="cpu"
)

# Load stored documents for BM25
data = collection.get(
    include=["documents", "metadatas"]
)

documents = data["documents"]
metadatas = data["metadatas"]
ids = data["ids"]

id_to_index = {
    doc_id: i for i, doc_id in enumerate(ids)
}


def tokenize(text):
    return re.findall(r"\w+", text.lower())


# Create BM25 index
corpus = [tokenize(doc) for doc in documents]

bm25 = BM25Okapi(corpus)


def search_document(query, top_k=TOP_K):

    candidate_count = min(10, len(documents))

    # 1. Semantic search
    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    ).tolist()

    vector_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=candidate_count
    )

    vector_ids = vector_results["ids"][0]

    # 2. BM25 keyword search
    bm25_scores = bm25.get_scores(
        tokenize(query)
    )

    bm25_indices = sorted(
        range(len(bm25_scores)),
        key=lambda i: bm25_scores[i],
        reverse=True
    )[:candidate_count]

    # 3. Combine rankings using
    # Reciprocal Rank Fusion
    hybrid_scores = {}

    for rank, doc_id in enumerate(vector_ids, start=1):

        hybrid_scores[doc_id] = (
            hybrid_scores.get(doc_id, 0)
            + VECTOR_WEIGHT / (60 + rank)
        )

    for rank, index in enumerate(bm25_indices, start=1):

        doc_id = ids[index]

        hybrid_scores[doc_id] = (
            hybrid_scores.get(doc_id, 0)
            + BM25_WEIGHT / (60 + rank)
        )

    # 4. Rank combined results
    ranked_ids = sorted(
        hybrid_scores,
        key=hybrid_scores.get,
        reverse=True
    )[:top_k]

    # 5. Return relevant context and metadata
    results = []

    for doc_id in ranked_ids:

        index = id_to_index[doc_id]

        metadata = metadatas[index]

        results.append({
            "source": metadata["source"],
            "pdf_page": metadata["pdf_page"],
            "printed_page": metadata["printed_page"],
            "content": documents[index]
        })

    return results


print(f"Hybrid retriever ready: {len(documents)} chunks")


if __name__ == "__main__":

    query = "Research and development expenses 2023 2022"

    results = search_document(query)

    for result in results:

        print("\n" + "=" * 60)

        print("Printed Page:", result["printed_page"])

        print("PDF Page:", result["pdf_page"])

        print(result["content"])