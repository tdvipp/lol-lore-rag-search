from .hybrid_search import HybridSearch
import openai
import dotenv
import os
dotenv.load_dotenv()

def rag(query):
    hybrid_search = HybridSearch()
    results = hybrid_search.rrf_search(query, k=60, limit=5)
    docs = "\n".join([ f"doc_id: {result[0]}\ncontent: {result[1]['document']}" for result in results])
    prompt = f"""You are a lore expert for the League of Legends universe (Runeterra).
Your task is to provide a natural-language answer to the user's query based on champion bios and stories retrieved during search.
Provide a comprehensive answer that addresses the user's query. Reference specific champions, regions, and events where relevant.

Query: {query}

Documents:
{docs}

Instructions:
- Provide a comprehensive answer that addresses the query
- Cite sources in the format [1], [2], etc. when referencing information
- If sources disagree, mention the different viewpoints
- If the answer isn't in the provided documents, say "I don't have enough information"
- Be direct and informative

Answer:"""
    client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    response = client.responses.create(
        model="gpt-4o-mini",
        input=prompt,
    )
    return results, response.output_text.strip()