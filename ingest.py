
# ingest.py file is responsible for processing the PDF document and storing it in the vector database
import re
import pymupdf
import chromadb

from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import (
    PDF_PATH,
    CHROMA_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP
)


def extract_chunks():

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = []

    with pymupdf.open(PDF_PATH) as doc:

        for index, page in enumerate(doc):

            text = page.get_text(sort=True)

            matches = re.findall(
                r"Form\s+10-K\s*[|–-]\s*(\d+)",
                text,
                re.IGNORECASE
            )

            printed_page = int(matches[-1]) if matches else -1

            # Remove browser-generated headers and footers
            lines = text.splitlines()

            lines = [
                line for line in lines
                if not line.strip().startswith("https://")
                and not re.search(
                    r"Form\s+10-K\s*[|–-]\s*\d+",
                    line
                )
                and not re.search(
                    r"\d{1,2}/\d{1,2}/\d{2,4},",
                    line
                )
            ]

            clean_text = "\n".join(lines).strip()

            if not clean_text:
                continue

            # Preserve complete financial tables
            is_financial_page = (
                "CONSOLIDATED STATEMENTS" in clean_text.upper()
                or "Segment operating income" in clean_text
                or (
                    "Net sales" in clean_text
                    and "Operating income" in clean_text
                )
            )

            if is_financial_page:
                page_chunks = [clean_text]
            else:
                page_chunks = splitter.split_text(clean_text)

            for chunk_index, chunk in enumerate(page_chunks):

                chunks.append({
                    "id": f"page_{index + 1}_chunk_{chunk_index}",
                    "content": chunk,
                    "metadata": {
                        "source": PDF_PATH.name,
                        "pdf_page": index + 1,
                        "printed_page": printed_page,
                        "chunk_index": chunk_index
                    }
                })

    return chunks


def ingest():

    print("Extracting PDF and creating chunks...")

    chunks = extract_chunks()

    print(f"Total chunks: {len(chunks)}")

    print("Loading embedding model...")

    model = SentenceTransformer(
        EMBEDDING_MODEL,
        device="cpu"
    )

    print("Generating embeddings...")

    documents = [chunk["content"] for chunk in chunks]

    embeddings = model.encode(
        documents,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True
    ).tolist()

    print("Storing embeddings in ChromaDB...")

    client = chromadb.PersistentClient(
        path=str(CHROMA_PATH)
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
        embedding_function=None
    )

    collection.upsert(
        ids=[chunk["id"] for chunk in chunks],
        documents=documents,
        embeddings=embeddings,
        metadatas=[chunk["metadata"] for chunk in chunks]
    )

    print("\nIngestion completed successfully!")
    print(f"Stored documents: {collection.count()}")
    print(f"Embedding dimensions: {len(embeddings[0])}")
    print(f"Database location: {CHROMA_PATH}")


if __name__ == "__main__":
    ingest()