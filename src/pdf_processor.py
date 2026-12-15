
import pymupdf


def extract_pdf_text(pdf_path):

    extracted_pages = []

    # Open the PDF document
    document = pymupdf.open(pdf_path)

    # Read each page
    for page_number, page in enumerate(document, start=1):

        # Extract text from the current page
        text = page.get_text("text")

        # Ignore pages without extractable text
        if text.strip():

            extracted_pages.append({
                "page_number": page_number,
                "text": text.strip()
            })

    document.close()

    return extracted_pages
