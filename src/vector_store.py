
import chromadb


client = chromadb.PersistentClient(
    path="database/chroma_db"
)

collection = client.get_or_create_collection(
    name="document_collection",
    metadata={"hnsw:space": "cosine"}
)


def store_chunks(chunks, embeddings, document_name, document_id=None):

    if len(chunks) != len(embeddings):
        raise ValueError("Chunks and embeddings count must match")

    if not chunks:
        return

    document_id = document_id or document_name

    ids = []
    documents = []
    metadatas = []
    vectors = []

    for chunk, embedding in zip(chunks, embeddings):

        chunk_id = chunk["chunk_id"]

        ids.append(f"{document_id}_{chunk_id}")
        documents.append(chunk["text"])

        metadatas.append({
            "chunk_id": chunk_id,
            "page_number": chunk["page_number"],
            "source": document_name,
            "document_id": document_id
        })

        vectors.append(embedding.tolist())

    collection.upsert(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=vectors
    )

    print(f"Stored {len(ids)} chunks from {document_name}")


def search_similar_chunks(query_embedding, top_k=5):

    if collection.count() == 0:
        return []

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=min(top_k, collection.count())
    )

    retrieved_chunks = []

    if not results["documents"] or not results["documents"][0]:
        return retrieved_chunks

    for i in range(len(results["documents"][0])):

        retrieved_chunks.append({
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i]
        })

    return retrieved_chunks


def list_documents():

    records = collection.get(include=["metadatas"])

    documents = {}

    for metadata in records["metadatas"]:

        doc_id = metadata.get("document_id")

        if not doc_id:
            doc_id = f"legacy:{metadata.get('source', 'unknown')}"

        if doc_id not in documents:
            documents[doc_id] = {
                "document_id": doc_id,
                "source": metadata.get("source", "Unknown"),
                "chunks": 0
            }

        documents[doc_id]["chunks"] += 1

    return list(documents.values())


def delete_document(document_id):

    if document_id.startswith("legacy:"):
        source_name = document_id.replace("legacy:", "", 1)
        collection.delete(where={"source": source_name})
    else:
        collection.delete(where={"document_id": document_id})
