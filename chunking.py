
from pathlib import Path
import json

text = Path("extracted_text.txt").read_text(encoding="utf-8")

chunk_size = 500
overlap = 100


chunks = []

start = 0

while start < len(text):
    end = start + chunk_size

    chunk = text[start:end]
    chunks.append(chunk)

    start += chunk_size - overlap


print("Total chunks:", len(chunks))

for i, chunk in enumerate(chunks):
    print(f"\n--- CHUNK {i + 1} ---")
    print(chunk)




with open("chunks.json", "w", encoding="utf-8") as file:
    json.dump(chunks, file, ensure_ascii=False, indent=2)

print("Chunks saved to chunks.json")
