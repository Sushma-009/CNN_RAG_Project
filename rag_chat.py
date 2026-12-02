
import os
import json
import faiss
import numpy as np

from dotenv import load_dotenv
from google import genai
from google.genai import types

# STEP 1: Load API key
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found. Check .env")

client = genai.Client(api_key=api_key)

# STEP 2: Load document chunks
with open("embeddings.json", "r", encoding="utf-8") as file:
    documents = json.load(file)

# STEP 3: Load FAISS index
index = faiss.read_index("cnn_faiss.index")

# STEP 4: Accept user question
question = input("\nAsk a question about CNNs: ")

# STEP 5: Generate question embedding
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

# STEP 6: Normalize query vector
faiss.normalize_L2(query_vector)

# STEP 7: Retrieve relevant chunks
top_k = min(3, index.ntotal)

scores, indices = index.search(query_vector, top_k)

retrieved_chunks = []

for score, idx in zip(scores[0], indices[0]):
    if idx == -1:
        continue

    retrieved_chunks.append({
        "text": documents[idx]["text"],
        "score": float(score),
        "chunk_id": documents[idx]["chunk_id"]
    })

# STEP 8: Prepare context
context = ""

for item in retrieved_chunks:
    context += (
        f"\nChunk {item['chunk_id']}:\n"
        f"{item['text']}\n"
    )

# STEP 9: Generate answer using Gemini
prompt = f"""
Answer the user's question using only the
information provided in the context below.

If the answer is not available in the context,
clearly say that the PDF does not provide
enough information to answer.

Do not invent facts.

CONTEXT:
{context}

QUESTION:
{question}
"""

answer = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=prompt
)

# STEP 10: Display final answer
print("\n" + "=" * 50)
print("RAG GENERATED ANSWER")
print("=" * 50)

print(answer.text)

print("\nRetrieved source chunks:")

for item in retrieved_chunks:
    print(
        f"Chunk {item['chunk_id']} "
        f"(similarity: {item['score']:.4f})"
    )
