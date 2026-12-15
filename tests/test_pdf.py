
from src.pdf_processor import extract_pdf_text


pdf_path = "data/uploads/sample.pdf"

pages = extract_pdf_text(pdf_path)

print("PDF extraction successful!")
print("Total pages extracted:", len(pages))

for page in pages[:2]:

    print("\nPage:", page["page_number"])
    print(page["text"][:500])
