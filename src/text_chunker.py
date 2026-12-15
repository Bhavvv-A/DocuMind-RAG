
def chunk_pages(pages, chunk_size=500, overlap=100):

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size")

    all_chunks = []

    for page in pages:

        text = page["text"]
        page_number = page["page_number"]

        start = 0

        while start < len(text):

            end = min(start + chunk_size, len(text))

            # Avoid cutting words at the end
            if end < len(text):
                boundary = text.rfind(" ", start, end)

                if boundary > start:
                    end = boundary

            chunk_text = text[start:end].strip()

            if chunk_text:

                all_chunks.append({
                    "chunk_id": len(all_chunks),
                    "page_number": page_number,
                    "text": chunk_text
                })

            if end == len(text):
                break

            # Move forward while retaining overlap
            start = max(start + 1, end - overlap)

    return all_chunks
