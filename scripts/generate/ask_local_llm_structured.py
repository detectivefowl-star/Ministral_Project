from pathlib import Path
from sentence_transformers import SentenceTransformer
import chromadb
import ollama

BASE_DIR = Path("C:/Ministral_Project")
CHROMA_DIR = str(BASE_DIR / "data" / "embeddings")

EMBED_MODEL = "all-MiniLM-L6-v2"
COLLECTION_NAME = "campaign_chunks"
OLLAMA_MODEL = "deepseek-r1:8b"


def retrieve_context(query: str, top_k: int = 4):
    model = SentenceTransformer(EMBED_MODEL)
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_collection(name=COLLECTION_NAME)

    query_embedding = model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]

    context_blocks = []
    for i, (doc, meta) in enumerate(zip(documents, metadatas), start=1):
        source = meta.get("source_file", "Unknown")
        chunk_index = meta.get("chunk_index", "Unknown")
        context_blocks.append(f"[Source {i}: {source} | Chunk {chunk_index}]\n{doc}")

    return "\n\n".join(context_blocks)


def build_prompt(user_query: str, context: str) -> str:
    return f"""
You are a campaign intelligence assistant working only from the provided campaign knowledge.

Strict rules:
- Use only the provided context.
- Do not invent facts, scripts, source names, or metrics.
- If something is not clearly supported, say it is not available in the current knowledge base.
- Be practical, concise, and businesslike.
- Group overlapping ideas together.
- Do not quote long passages unless necessary.

Return your answer in exactly this structure:

Summary:
<2 to 4 sentences>

Key Patterns:
1. <pattern name>: <brief explanation>
2. <pattern name>: <brief explanation>
3. <pattern name>: <brief explanation>

Best Supporting Examples:
- <short example or paraphrase> [source file name]
- <short example or paraphrase> [source file name]
- <short example or paraphrase> [source file name]

Cautions:
- <any weakness, inconsistency, or limitation found in the source material>

Context:
{context}

User request:
{user_query}

Answer:
""".strip()


def main():
    query = input("Enter your request: ").strip()
    if not query:
        print("No request entered.")
        return

    print("\\nRetrieving context...\\n")
    context = retrieve_context(query, top_k=4)

    print("Sending prompt to local Ollama model...\\n")
    prompt = build_prompt(query, context)

    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    answer = response["message"]["content"]
    print("=" * 100)
    print("STRUCTURED LOCAL LLM ANSWER")
    print("=" * 100)
    print(answer)


if __name__ == "__main__":
    main()