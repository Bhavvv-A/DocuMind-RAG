
from src.pdf_processor import extract_pdf_text
from src.text_chunker import chunk_pages
from src.embeddings import generate_embeddings, generate_query_embedding
from src.vector_store import store_chunks, search_similar_chunks


# Step 1: Extract PDF text
pages = extract_pdf_text("data/uploads/sample.pdf")

# Step 2: Generate chunks
chunks = chunk_pages(pages, chunk_size=500, overlap=100)

print("Total chunks:", len(chunks))


# Step 3: Generate embeddings
embeddings = generate_embeddings(chunks)


# Step 4: Store vectors in ChromaDB
store_chunks(chunks, embeddings, "sample.pdf")


# Step 5: Generate a question embedding
question = "What is dimensionality reduction?"

query_embedding = generate_query_embedding(question)


# Step 6: Search for similar chunks
results = search_similar_chunks(query_embedding, top_k=5)


# Step 7: Display retrieved results
print("\nTop 5 relevant chunks:\n")

for result in results:

    print("Source:", result["metadata"]["source"])
    print("Page:", result["metadata"]["page_number"])
    print("Distance:", round(result["distance"], 4))
    print("Text:", result["text"][:300])
    print("-" * 50)
