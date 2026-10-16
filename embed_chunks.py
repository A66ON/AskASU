import json
import numpy as np
from fastembed import TextEmbedding

CHUNKS_PATH = "data/chunks/chunks.jsonl"
VECTOR_DIR = "data/vector_store"
EMBEDDINGS_PATH = f"{VECTOR_DIR}/embeddings.npy"
METADATA_PATH = f"{VECTOR_DIR}/metadata.jsonl"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_chunks(path):
    chunks = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def main():
    import os
    os.makedirs(VECTOR_DIR, exist_ok=True)

    chunks = load_chunks(CHUNKS_PATH)
    print(f"Loaded {len(chunks)} chunks from {CHUNKS_PATH}")

    # Downloads a small (~90MB) onnx model automatically on first use - no API
    # key needed, and no grpc/telemetry dependency (unlike chromadb's default
    # embedding function, which pulls in grpcio and can get blocked by
    # locked-down/managed-machine Application Control policies).
    print(f"Loading embedding model ({MODEL_NAME})...")
    model = TextEmbedding(model_name=MODEL_NAME)

    texts = [c["text"] for c in chunks]
    print("Embedding all chunks...")
    vectors = list(model.embed(texts, batch_size=64))
    embeddings = np.array(vectors, dtype=np.float32)

    # normalize so a plain dot product gives cosine similarity at query time
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1
    embeddings = embeddings / norms

    np.save(EMBEDDINGS_PATH, embeddings)
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps({"id": c["id"], "source": c["source"], "page": c["page"], "text": c["text"]}, ensure_ascii=False) + "\n")

    print(f"\nDone. Saved {len(chunks)} embeddings to {EMBEDDINGS_PATH}")
    print(f"Saved matching metadata to {METADATA_PATH}")


if __name__ == "__main__":
    main()
