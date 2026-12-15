
from src.pdf_processor import extract_pdf_text
from src.text_chunker import chunk_pages


# Extract PDF text
pages = extract_pdf_text("data/uploads/sample.pdf")

# Generate chunks
chunks = chunk_pages(
    pages,
    chunk_size=500,
    overlap=100
)

print("Chunking successful!")
print("Total pages:", len(pages))
print("Total chunks:", len(chunks))

# Display first 3 chunks
for chunk in chunks[:3]:

    print("\nChunk ID:", chunk["chunk_id"])
    print("Page:", chunk["page_number"])
    print("Text:", chunk["text"])
    print("-" * 50)
