from pathlib import Path
from datetime import datetime
from sentence_transformers import SentenceTransformer
import chromadb
import ollama

BASE_DIR = Path("C:/Ministral_Project")
CHROMA_DIR = str(BASE_DIR / "data" / "embeddings")
OUTPUT_DIR = BASE_DIR / "outputs" / "pitches"

EMBED_MODEL = "all-MiniLM-L6-v2"
COLLECTION_NAME = "campaign_chunks"
OLLAMA_MODEL = "deepseek-r1:8b"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def retrieve_context(query: str, top_k: int = 5):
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


def build_prompt(user_request: str, context: str) -> str:
    return f"""
You are a campaign pitch generation assistant working only from the provided campaign knowledge.

Strict rules:
- Use only the provided context.
- Do not invent campaign facts, savings amounts, benefits, approvals, or compliance claims not present in the context.
- Keep the wording natural, human, and suitable for real outbound call-center use.
- Do not say "I am calling from Medicare" unless the exact source context clearly supports that wording.
- Prefer softer wording like "calling regarding Medicare coverage" or "calling about your Medicare coverage."
- Do not copy source lines word-for-word.
- Each pitch must feel like a fresh variation.
- Each pitch should be 2 to 4 sentences long.
- Each pitch must include:
  1. a natural opener,
  2. a brief reason for the call,
  3. a smooth qualification question asking whether the person has Medicare Part A and Part B.
- Make the tone sound like a real transfer-focused call opener, not a formal letter or chatbot.
- Avoid robotic repetition across pitches.
- Do not include chain-of-thought, hidden reasoning, or the raw context in your final answer.

Return your answer in exactly this structure:

Campaign Type:
<short label>

Generated Pitches:
1.
Hook Style: <short label>
Pitch: <2 to 4 sentence full pitch>

2.
Hook Style: <short label>
Pitch: <2 to 4 sentence full pitch>

3.
Hook Style: <short label>
Pitch: <2 to 4 sentence full pitch>

4.
Hook Style: <short label>
Pitch: <2 to 4 sentence full pitch>

5.
Hook Style: <short label>
Pitch: <2 to 4 sentence full pitch>

Why These Work:
- <reason>
- <reason>
- <reason>

Source Basis:
- <file name only>
- <file name only>
- <file name only>

User request:
{user_request}

Campaign knowledge:
{context}

Answer:
""".strip()


def clean_answer(answer: str) -> str:
    bad_markers = [
        "Campaign knowledge:",
        "Context:",
        "</think>",
        "<think>",
        "<\\begin",
        "Can't find what you're looking for?"
    ]

    for marker in bad_markers:
        if marker in answer:
            answer = answer.split(marker)[0].strip()

    return answer.strip()


def save_output(user_request: str, answer: str, sources: list[str]):
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_file = OUTPUT_DIR / f"pitches_{timestamp}.txt"

    with open(output_file, "w", encoding="utf-8") as f:
        f.write("USER REQUEST\n")
        f.write("=" * 80 + "\n")
        f.write(user_request + "\n\n")

        f.write("SOURCES USED\n")
        f.write("=" * 80 + "\n")
        for source in sources:
            f.write(f"- {source}\n")
        f.write("\n")

        f.write("GENERATED PITCHES\n")
        f.write("=" * 80 + "\n")
        f.write(answer)

    print(f"Saved pitch output to: {output_file}")


def main():
    user_request = input("Enter your pitch request: ").strip()
    if not user_request:
        print("No request entered.")
        return

    print("\nRetrieving context...\n")
    context, sources = retrieve_context(user_request, top_k=5)

    print("Sending prompt to local Ollama model...\n")
    prompt = build_prompt(user_request, context)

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
    answer = clean_answer(answer)

    print("=" * 100)
    print("GENERATED PITCH OUTPUT")
    print("=" * 100)
    print(answer)
    print()

    save_output(user_request, answer, sources)


if __name__ == "__main__":
    main()