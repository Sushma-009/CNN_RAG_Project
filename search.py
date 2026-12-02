
import os
import json
import faiss
import numpy as np

from dotenv import load_dotenv
from google import genai
from google.genai import types


load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found.")

client = genai.Client(api_key=api_key)

with open("embeddings.json", "r", encoding="utf-8") as file:
    documents = json.load(file)

index = faiss.read_index("cnn_faiss.index")

print("FAISS index loaded!")
print("Stored vectors:", index.ntotal)


question = input("\nAsk a question about CNNs: ")


response = client.models.embed_content(
    model="gemini-embedding-2",
    contents=question,
    config=types.EmbedContentConfig(
        output_dimensionality=768
    )
)

query_vector = np.array(
    response.embeddings[0].values,
    dtype="float32"
).reshape(1, -1)


faiss.normalize_L2(query_vector)


top_k = min(3, index.ntotal)

scores, indices = index.search(query_vector, top_k)


print("\nMost relevant information from your PDF:")

for rank, (score, idx) in enumerate(
    zip(scores[0], indices[0]), start=1
):
    print(f"\n--- RESULT {rank} ---")
    print(f"Similarity score: {score:.4f}")
    print(documents[idx]["text"])
