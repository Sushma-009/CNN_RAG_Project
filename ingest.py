
from pathlib import Path
from pypdf import PdfReader


data_folder = Path("data")
pdf_files = list(data_folder.glob("*.pdf"))


if not pdf_files:
    raise FileNotFoundError(
       "No PDF found. Please place your CNN PDF inside the data folder."
    )   

pdf_path = pdf_files[0]

print(f"Reading PDF: {pdf_path.name}")


reader = PdfReader(pdf_path)

print(f"Total pages: {len(reader.pages)}")


all_text = []

for page_number, page in enumerate(reader.pages, start=1):
    page_text = page.extract_text() or ""

    all_text.append(page_text)

    print(f"\n--- PAGE {page_number} ---")
    print(page_text[:1000])
    print(f"\nCharacters extracted: {len(page_text)}")


full_text = "\n".join(all_text)


output_path = Path("extracted_text.txt")
output_path.write_text(full_text, encoding="utf-8")

print("\nPDF extraction completed!")
print(f"Total characters: {len(full_text)}")
print(f"Extracted text saved to: {output_path}")
