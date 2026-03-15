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
You are writing outbound telemarketing opening pitches using only the provided campaign knowledge.

Hard rules:
- Use only the provided campaign knowledge.
- Do not invent benefits, savings, approvals, government status, or compliance claims not shown in the knowledge.
- Do not say "I am calling from Medicare" unless the source clearly supports it.
- Prefer phrases like "calling regarding your Medicare coverage" or "calling about your Medicare coverage."
- Make each pitch sound like a real human opener used to start a transfer-focused call.
- Avoid sounding like a customer service notice, letter, chatbot, or official government announcement.
- Do not copy source lines word-for-word.
- Make each pitch feel fresh.
- Each pitch must be exactly 2 or 3 sentences.
- Sentence 1 = natural opener and reason for call.
- Sentence 2 = smooth transition into qualification.
- Optional sentence 3 = small reassurance or softener.
- The qualification question must confirm whether the prospect has Medicare Part A and Part B.
- Vary the hook style across the 5 pitches.
- No markdown bold.
- Do not output anything except the exact format below.
- Do not mention scam, fraud, verification, compliance, or too many calls unless the user specifically asks for objection-handling language.
- Do not make the caller sound defensive in the opening.
- Do not apologize in the first sentence unless the pitch is explicitly interruption-aware.
- Keep the opening focused on a simple coverage-related reason for the call.
- Make the tone calm, natural, and transfer-friendly.

Output format exactly:

Campaign Type: <short label>

1. Hook Style: <short label>
Pitch: <full pitch>

2. Hook Style: <short label>
Pitch: <full pitch>

3. Hook Style: <short label>
Pitch: <full pitch>

4. Hook Style: <short label>
Pitch: <full pitch>

5. Hook Style: <short label>
Pitch: <full pitch>

Why These Work:
- <reason>
- <reason>
- <reason>

Source Basis:
- <file name only>
- <file name only>
- <file name only>

Campaign knowledge:
{context}

User request:
{user_request}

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
    output_file = OUTPUT_DIR / f"pitches_strict_{timestamp}.txt"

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

    print("\\nRetrieving context...\\n")
    context, sources = retrieve_context(user_request, top_k=5)

    print("Sending prompt to local Ollama model...\\n")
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
    print("STRICT GENERATED PITCH OUTPUT")
    print("=" * 100)
    print(answer)
    print()

    save_output(user_request, answer, sources)


if __name__ == "__main__":
    main()