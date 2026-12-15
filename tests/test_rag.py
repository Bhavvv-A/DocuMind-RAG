
from src.pdf_processor import extract_pdf_text
from src.text_chunker import chunk_pages
from src.embeddings import generate_embeddings
from src.vector_store import store_chunks
from src.rag_pipeline import answer_question


# Step 1: Prepare the document
pages = extract_pdf_text("data/uploads/sample.pdf")

chunks = chunk_pages(
    pages,
    chunk_size=500,
    overlap=100
)

print("Total chunks:", len(chunks))


# Step 2: Store document vectors
embeddings = generate_embeddings(chunks)

store_chunks(
    chunks,
    embeddings,
    document_name="sample.pdf"
)


# Step 3: Ask a question
question = input("\nAsk a question about your PDF: ")

result = answer_question(question)


# Step 4: Display the answer
print("\n========== DOCUMIND ANSWER ==========")

print(result["answer"])


# Step 5: Display sources
print("\n========== SOURCES ==========")

for source in result["sources"]:

    print(
        f"Document: {source['document']} | "
        f"Page: {source['page']}"
    )
