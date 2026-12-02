
import os
import json

from dotenv import load_dotenv
from google import genai
from google.genai import types

# Step 1: Load API key
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found. Check your .env file.")

# Step 2: Initialize Gemini client
client = genai.Client(api_key=api_key)

# Step 3: Load text chunks
with open("chunks.json", "r", encoding="utf-8") as file:
    chunks = json.load(file)

print("Total chunks:", len(chunks))

# Step 4: Generate embeddings
embedded_chunks = []

for index, chunk in enumerate(chunks):

    if not chunk.strip():
        continue

    response = client.models.embed_content(
        model="gemini-embedding-2",
        contents=chunk,
        config=types.EmbedContentConfig(
            output_dimensionality=768
        )
    )

    vector = response.embeddings[0].values

    embedded_chunks.append({
        "chunk_id": index,
        "text": chunk,
        "embedding": vector
    })

    print(f"Embedded chunk {index + 1}/{len(chunks)}")

# Step 5: Save embeddings
with open("embeddings.json", "w", encoding="utf-8") as file:
    json.dump(embedded_chunks, file)

print("\nEmbedding generation completed!")
print("Total embedded chunks:", len(embedded_chunks))
print("Vector dimensions:", len(embedded_chunks[0]["embedding"]))
print("Saved to embeddings.json")
