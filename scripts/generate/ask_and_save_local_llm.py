from pathlib import Path
from datetime import datetime
from sentence_transformers import SentenceTransformer
import chromadb
import ollama

BASE_DIR = Path("C:/Ministral_Project")
CHROMA_DIR = str(BASE_DIR / "data" / "embeddings")
OUTPUT_DIR = BASE_DIR / "outputs" / "analyses"

EMBED_MODEL = "all-MiniLM-L6-v2"
COLLECTION_NAME = "campaign_chunks"
OLLAMA_MODEL = "deepseek-r1:8b"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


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
    source_files = []

    for i, (doc, meta) in enumerate(zip(documents, metadatas), start=1):
        source = meta.get("source_file", "Unknown")
        chunk_index = meta.get("chunk_index", "Unknown")
        source_files.append(source)
        context_blocks.append(f"[Context {i} | {source} | Chunk {chunk_index}]\n{doc}")

    return "\n\n".join(context_blocks), sorted(set(source_files))


def build_prompt(user_query: str, context: str) -> str:
    return f"""
You are a campaign intelligence assistant working only from the provided campaign knowledge.

Strict rules:
- Use only the provided context.
- Do not invent facts, scripts, source names, or metrics.
- If something is not clearly supported, say it is not available in the current knowledge base.
- Be practical, concise, and businesslike.
- Group overlapping ideas together.

Return your answer in exactly this structure:

Summary:
<2 to 4 sentences>

Key Patterns:
1. <pattern name>: <brief explanation>
2. <pattern name>: <brief explanation>
3. <pattern name>: <brief explanation>

Best Supporting Examples:
- <short example or paraphrase> [file name only]
- <short example or paraphrase> [file name only]
- <short example or paraphrase> [file name only]

Cautions:
- <any weakness, inconsistency, or limitation found in the source material>

Context:
{context}

User request:
{user_query}

Answer:
""".strip()


def save_output(query: str, answer: str, sources: list[str]):
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_file = OUTPUT_DIR / f"analysis_{timestamp}.txt"

    with open(output_file, "w", encoding="utf-8") as f:
        f.write("USER REQUEST\n")
        f.write("=" * 80 + "\n")
        f.write(query + "\n\n")

        f.write("SOURCES USED\n")
        f.write("=" * 80 + "\n")
        for source in sources:
            f.write(f"- {source}\n")
        f.write("\n")

        f.write("LOCAL LLM OUTPUT\n")
        f.write("=" * 80 + "\n")
        f.write(answer)

    print(f"Saved output to: {output_file}")


def main():
    query = input("Enter your request: ").strip()
    if not query:
        print("No request entered.")
        return

    print("\nRetrieving context...\n")
    context, sources = retrieve_context(query, top_k=4)

    print("Sending prompt to local Ollama model...\n")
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
    print("LOCAL LLM ANSWER")
    print("=" * 100)
    print(answer)
    print()

    save_output(query, answer, sources)


if __name__ == "__main__":
    main()