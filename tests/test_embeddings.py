
from src.pdf_processor import extract_pdf_text
from src.text_chunker import chunk_pages
from src.embeddings import generate_embeddings, generate_query_embedding


# Step 1: Extract PDF text
pages = extract_pdf_text("data/uploads/sample.pdf")

# Step 2: Generate chunks
chunks = chunk_pages(
    pages,
    chunk_size=500,
    overlap=100
)

print("Total chunks:", len(chunks))


# Step 3: Generate embeddings
embeddings = generate_embeddings(chunks)

print("\nEmbedding generation successful!")

# Step 4: Check embedding dimensions
print("Total embeddings:", len(embeddings))
print("Vector dimensions:", embeddings.shape[1])

# Step 5: Display first embedding
print("\nFirst embedding:")
print(embeddings[0][:10])


# Step 6: Test question embedding
question = "What is dimensionality reduction?"

query_vector = generate_query_embedding(question)

print("\nQuestion embedding dimensions:", len(query_vector))
print("Embedding test completed!")
