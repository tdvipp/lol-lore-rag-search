from pathlib import Path
import json
import pickle
import os
import re

from sentence_transformers import SentenceTransformer
import numpy as np

CACHE_PATH = Path("cache")
DATA_PATH = Path("data")
BIO_DATA_PATH = DATA_PATH / "templated_bios.jsonl"
STORIES_DATA_PATH = DATA_PATH / "templated_stories.jsonl"

class SemanticSearch:
    embeddings: dict[str, np.ndarray] = {}
    documents: list[dict] = []
    document_map: dict[str, dict] = {}
    def __init__(self, model_name = "all-MiniLM-L6-v2") -> None:
        self.model = SentenceTransformer(model_name)

    def search(self, query, limit):
        if not self.embeddings:
            raise ValueError("No embeddings loaded. Call `load_or_create_embeddings` first.")
        
        query_embedding = self.generate_embeddings(query)
        similarities = []
        for document_id, document in self.document_map.items():
            similarity = cosine_similarity(query_embedding, self.embeddings.get(document_id, None))
            similarities.append((document_id, similarity))
        similarities.sort(key=lambda x: x[1], reverse=True)
        results = []
        for document_id, similarity in similarities[:limit]:
            results.append({
                "id": document_id,
                "similarity": similarity,
                "content": self.document_map[document_id]["content"]
            })
        return results

    def generate_embeddings(self, text: str):
        if text.strip() == "":
            raise ValueError("Text cannot be empty")
        embedding = self.model.encode([text], show_progress_bar=True)[0]
        return embedding

    def build_embeddings(self, documents: list[dict]):
        self.documents = documents
        for document in documents:
            self.document_map[document["id"]] = document
            self.embeddings[document["id"]] = self.generate_embeddings(document["content"])
        return self.embeddings

    def load_or_create_embeddings(self, documents):
        if (CACHE_PATH / "embeddings.npy").exists():
            self.embeddings = np.load(CACHE_PATH / "embeddings.npy", allow_pickle=True).item()
            if len(self.embeddings) == len(documents):
                return self.embeddings
        return self.build_embeddings(documents)

    def build(self) -> None:
        bios = _load_jsonl(BIO_DATA_PATH)
        stories = _load_jsonl(STORIES_DATA_PATH)
        documents = []
        for bio in bios:
            documents.append({
                "id": f"bio_{bio['doc_id']}",
                "content": bio["information"]
            })
        for story in stories:
            documents.append({
                "id": f"story_{story['doc_id']}",
                "content": story["information"]
            })
        self.build_embeddings(documents)

    def save(self) -> None:
        os.makedirs(CACHE_PATH, exist_ok=True)
        np.save(CACHE_PATH / "embeddings.npy", self.embeddings, allow_pickle=True)
        with (CACHE_PATH / "document_map.pkl").open("wb") as f:
            pickle.dump(self.document_map, f)
        with (CACHE_PATH / "documents.pkl").open("wb") as f:
            pickle.dump(self.documents, f)

    def load(self) -> None:
        os.makedirs(CACHE_PATH, exist_ok=True)
        try:
            self.embeddings = np.load(CACHE_PATH / "embeddings.npy", allow_pickle=True).item()
            with (CACHE_PATH / "document_map.pkl").open("rb") as f:
                self.document_map = pickle.load(f)
            with (CACHE_PATH / "documents.pkl").open("rb") as f:
                self.documents = pickle.load(f)
        except FileNotFoundError:
            print("Embeddings not found. Please build the embeddings first.")
            exit(1)
        except Exception as e:
            raise Exception(f"Failed to load embeddings: {e}")


class ChunkedSemanticSearch(SemanticSearch):

    def __init__(self, model_name = "all-MiniLM-L6-v2") -> None:
        super().__init__(model_name)
        self.chunk_embeddings = None
        self.chunk_metadata = None

    def build_chunk_embeddings(self, documents):
        chunk_size = 4
        overlap = 1
        all_chunks: list[str] = []
        chunk_metadata: list[dict] = []
        self.documents = documents
        for document in documents:
            self.document_map[document["id"]] = document
            if document["content"].strip() == "":
                continue

            local_chunks: list[str] = []
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", document["content"].strip()) if s.strip()]
            for i in range(0, len(sentences), chunk_size):
                if i > overlap:
                    local_chunks.append(" ".join(sentences[i-overlap:i+chunk_size]))
                else:
                    local_chunks.append(" ".join(sentences[i:i+chunk_size]))
            for i, chunk in enumerate(local_chunks):
                all_chunks.append(chunk)
                chunk_metadata.append({"document_id": document["id"], "chunk_index": i, \
                    "total_chunks": len(local_chunks), "chunk": chunk})
        self.chunk_embeddings = self.model.encode(all_chunks, show_progress_bar=True)
        np.save(CACHE_PATH / "chunk_embeddings.npy", self.chunk_embeddings)
        with (CACHE_PATH / "chunk_metadata.json").open("w") as f:
            json.dump({"chunks": chunk_metadata, "total_chunks": len(all_chunks)}, f, indent=2)
        self.chunk_metadata = {"chunks": chunk_metadata, "total_chunks": len(all_chunks)}
        return self.chunk_embeddings

    def load_or_create_chunk_embeddings(self, documents: list[dict]) -> np.ndarray:
        self.documents = documents
        for document in documents:
            self.document_map[document["id"]] = document

        if (CACHE_PATH / "chunk_embeddings.npy").exists() and (CACHE_PATH / "chunk_metadata.json").exists():
            self.chunk_embeddings = np.load(CACHE_PATH / "chunk_embeddings.npy", allow_pickle=True)
            with (CACHE_PATH / "chunk_metadata.json").open("r") as f:
                self.chunk_metadata = json.load(f)
            return self.chunk_embeddings
        return self.build_chunk_embeddings(documents)

    def build(self) -> None:
        bios = _load_jsonl(BIO_DATA_PATH)
        stories = _load_jsonl(STORIES_DATA_PATH)
        documents = []
        for bio in bios:
            documents.append({
                "id": f"bio_{bio['doc_id']}",
                "content": bio["information"]
            })
        for story in stories:
            documents.append({
                "id": f"story_{story['doc_id']}",
                "content": story["information"]
            })
        self.load_or_create_chunk_embeddings(documents)

    def load(self) -> None:
        os.makedirs(CACHE_PATH, exist_ok=True)
        try:
            self.chunk_embeddings = np.load(CACHE_PATH / "chunk_embeddings.npy", allow_pickle=True)
            with (CACHE_PATH / "chunk_metadata.json").open("r") as f:
                self.chunk_metadata = json.load(f)
        except FileNotFoundError:
            print("Chunk embeddings not found. Please build the chunk embeddings first.")
            exit(1)
        except Exception as e:
            raise Exception(f"Failed to load chunk embeddings: {e}")
    
    def search_chunks(self, query: str, limit: int = 10):
        query_embedding = self.generate_embeddings(query)
        chunk_scores: list[dict] = []
        for i, chunk_embedding in enumerate(self.chunk_embeddings):
            score = cosine_similarity(query_embedding, chunk_embedding)
            chunk_scores.append({
                "chunk_index": self.chunk_metadata["chunks"][i]["chunk_index"],
                "document_id": self.chunk_metadata["chunks"][i]["document_id"],
                "score": score,
                "metadata": self.chunk_metadata["chunks"][i]
            })
        chunk_scores.sort(key=lambda x: x["score"], reverse=True)
        results: list[dict] = []
        seen_document_ids: set[str] = set()
        for chunk_score in chunk_scores:
            if len(results) >= limit:
                break
            if chunk_score["document_id"] in seen_document_ids:
                continue
            seen_document_ids.add(chunk_score["document_id"])
            results.append({
                "id": chunk_score["document_id"],
                "chunk_index": chunk_score["chunk_index"],
                "chunk": chunk_score["metadata"]["chunk"],
                "document": self.document_map[chunk_score["document_id"]]["content"][:100],
                "score": round(chunk_score["score"], 3),
                "metadata": chunk_score["metadata"]
            })
        return results


def cosine_similarity(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return dot_product / (norm1 * norm2)


def embed_query_text(query: str):
    instance = SemanticSearch()
    embedding = instance.generate_embeddings(query)
    print(f"Query: {query}")
    print(f"First 5 dimensions: {embedding[:5]}")
    print(f"Shape: {embedding.shape}")
    return embedding


def verify_embeddings():
    instance = SemanticSearch()
    bios = _load_jsonl(BIO_DATA_PATH)
    stories = _load_jsonl(STORIES_DATA_PATH)
    documents = []
    for bio in bios:
        documents.append({
            "id": f"bio_{bio['doc_id']}",
            "content": bio["information"]
        })
    for story in stories:
        documents.append({
            "id": f"story_{story['doc_id']}",
            "content": story["information"]
        })
    embeddings = instance.load_or_create_embeddings(documents)
    print(f"Number of docs:   {len(documents)}")
    print(f"Embeddings shape: {embeddings.shape[0]} vectors in {embeddings.shape[1]} dimensions")


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]



def embed_text(text: str):
    instance = SemanticSearch()
    embedding = instance.generate_embeddings(text)
    print(f"Text: {text}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Dimensions: {embedding.shape[0]}")


def verify_model():
    instance = SemanticSearch()
    print(f"Model loaded: {instance.model}")
    print(f"Max sequence length: {instance.model.max_seq_length}")