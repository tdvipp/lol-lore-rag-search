import os

from .keyword_search import InvertedIndex
from .semantic_search import ChunkedSemanticSearch, STORIES_DATA_PATH, BIO_DATA_PATH, _load_jsonl
import openai
import dotenv
from sentence_transformers import CrossEncoder

dotenv.load_dotenv()

class HybridSearch:
    def __init__(self, documents=None):
        if documents is None:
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
        self.semantic_search = ChunkedSemanticSearch()
        self.semantic_search.load_or_create_chunk_embeddings(documents)

        self.idx = InvertedIndex()
        self.idx.load()

    def _bm25_search(self, query, limit):
        self.idx.load()
        bm25_results = self.idx.bm25_search(query, limit)
        results = {}
        for result in bm25_results:
            results[result[0]] = {
                "document": result[1],
                "score": result[2]
            }
        return results

    def _semantic_search(self, query, limit):
        semantic_results = self.semantic_search.search_chunks(query, limit)
        results = {}
        for result in semantic_results:
            results[result["id"]] = {
                "document": result["document"],
                "score": result["score"]
            }
        return results

    def __normalize(self, results: dict[str, dict]) -> dict[str, dict]:
        scores = [result["score"] for id, result in results.items()]
        min_score = min(scores)
        max_score = max(scores)
        for id, result in results.items():
            results[id]["score"] = (result["score"] - min_score) / (max_score - min_score)
        return results

    def weighted_search(self, query, alpha, limit=5):
        bm25_results = self._bm25_search(query, limit=500)
        semantic_results = self._semantic_search(query, limit=500)
        bm25_results = self.__normalize(bm25_results)
        semantic_results = self.__normalize(semantic_results)
        results = []
        ids = bm25_results.keys() | semantic_results.keys()
        for id in ids:
            bm25_result = bm25_results.get(id, {}).get("score", 0)
            semantic_result = semantic_results.get(id, {}).get("score", 0)
            hybrid_score = alpha * bm25_result + (1 - alpha) * semantic_result
            results.append({
                "id": id,
                "document": bm25_results.get(id, {}).get("document", semantic_results.get(id, {}).get("document", "")),
                "hybrid_score": hybrid_score,
                "bm25_score": bm25_result,
                "semantic_score": semantic_result
            })
        return sorted(results, key=lambda x: x["hybrid_score"], reverse=True)[:limit]

    def rrf_search(self, query, k, limit=10):
        bm25_results = self._bm25_search(query, limit=500)
        semantic_results = self._semantic_search(query, limit=500)
        sorted_bm25_results = sorted(bm25_results.items(), key=lambda x: x[1]["score"], reverse=True)
        sorted_semantic_results = sorted(semantic_results.items(), key=lambda x: x[1]["score"], reverse=True)
        results = {}
        for i, (id, result) in enumerate(sorted_bm25_results):
            rank = i + 1
            results[id] = {
                "document": result["document"],
                "bm25_rank": rank,
                "bm25_rrf_score": rrf_score(rank, k),
            }
        for i, (id, result) in enumerate(sorted_semantic_results):
            rank = i + 1
            if id not in results:
                results[id] = {
                    "document": result["document"],
                }
            results[id]["semantic_rank"] = rank
            results[id]["semantic_rrf_score"] = rrf_score(rank, k)
        for id, result in results.items():
            result["rrf_score"] = result.get("bm25_rrf_score", 0) + result.get("semantic_rrf_score", 0)
        return sorted(results.items(), key=lambda x: x[1]["rrf_score"], reverse=True)[:limit]

def rrf_score(rank, k=60):
    return 1 / (k + rank)

def enhance_query(query, method):
    client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    if method == "spell":
        prompt = f"""Fix any spelling errors in the user-provided League of Legends lore search query below.
Correct only clear, high-confidence typos — including champion names, region names, and faction names.
Do not rewrite, add, remove, or reorder words.
Preserve punctuation and capitalization unless a change is required for a typo fix.
If there are no spelling errors, or if you're unsure, output the original query unchanged.
Output only the final query text, nothing else.
User query: "{query}"
        """
    elif method == "rewrite":
        prompt = f"""Rewrite the user-provided League of Legends lore search query below to be more specific and searchable.

Consider:
- Champion names, titles, and aliases (e.g. "the blind monk" -> "Lee Sin", "the nine-tailed fox" -> "Ahri")
- Runeterra regions and factions (Demacia, Noxus, Freljord, Ionia, Bilgewater, Shurima, Piltover, Zaun, Shadow Isles, Void)
- Lore themes (Ascension, Darkin, Void, yordle, vastaya, kinkou, black rose)
- Keep the rewritten query concise (under 10 words)
- It should be a keyword-style search query, specific enough to yield relevant lore results
- Don't use boolean logic

Examples:
- "the blind monk who trained under a dragon" -> "Lee Sin Shen dragon Ionia monk"
- "demon lady who eats memories" -> "Ahri vastaya spirit fox memories"
- "undead king in frozen wasteland" -> "Lissandra Freljord ice lich undead"
- "kid with magic rocks from the bottom of the sea" -> "Nami tidecaller depths ocean magic"

If you cannot improve the query, output the original unchanged.
Output only the rewritten query text, nothing else.

User query: "{query}"
"""
    elif method == "expand":
        prompt = f"""Expand the user-provided League of Legends lore search query with related terms.

Add synonyms, champion names, region names, and related lore concepts that might appear in champion bios or stories.
Keep expansions relevant and focused.
Output only the additional terms; they will be appended to the original query.

Examples:
- "undead warrior shadow isles" -> "undead revenant specter wraith death magic Black Mist"
- "rebel mage Demacia" -> "magic mage oppression rebellion Sylas Lux Galio mageseeker"
- "void monster hunger" -> "void Cho'Gath Kog'Maw Vel'Koz Rift corruption consume"

User query: "{query}"
"""
    response = client.responses.create(
        model="gpt-4o-mini",
        input=prompt,
    )
    print(f"Enhanced query ({method}): '{query}' -> '{response.output_text}'\n")
    return response.output_text.strip()


def individual_rerank(results, query, limit):
    client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    for id, result in results:
        document = result["document"]
        prompt = f"""Rate how well this League of Legends lore entry matches the search query.

Query: "{query}"
Lore entry: {document}

Consider:
- Direct relevance to the query (champion, region, faction, theme)
- How well the lore entry addresses what the user is looking for

Rate 0-10 (10 = perfect match).
Output ONLY the number in your response, no other text or explanation.

Score:"""
        response = client.responses.create(
            model="gpt-4o-mini",
            input=prompt,
        )
        result["rrf_score"] = response.output_text.strip()
    return sorted(results, key=lambda x: x[1]["rrf_score"], reverse=True)[:limit]

def cross_encoder_rerank(results, query, limit):
    cross_encoder = CrossEncoder("cross-encoder/ms-marco-TinyBERT-L2-v2")
    for id, result in results:
        document = result["document"]
        score = cross_encoder.predict([query, document])
        result["rrf_score"] = score
    return sorted(results, key=lambda x: x[1]["rrf_score"], reverse=True)[:limit]