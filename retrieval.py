
import json
import faiss
import numpy as np


with open("embeddings.json", "r", encoding="utf-8") as file:
    data = json.load(file)


vectors = np.array(
    [item["embedding"] for item in data],
    dtype="float32"
)

print("Original vector shape:", vectors.shape)


faiss.normalize_L2(vectors)


dimension = vectors.shape[1]

index = faiss.IndexFlatIP(dimension)

index.add(vectors)

print("Total vectors stored:", index.ntotal)


faiss.write_index(index, "cnn_faiss.index")

print("FAISS index saved successfully!")
