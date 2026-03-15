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


def retrieve_context(query: str, top_k: int = 15):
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


def clean_answer(answer: str) -> str:
    bad_phrases = [
        "Okay, here is",
        "using the provided campaign knowledge",
        "adhering strictly to the rules",
        "</think>",
        "<think>",
        "Can't find what you're looking for?"
    ]

    for phrase in bad_phrases:
        answer = answer.replace(phrase, "")

    return answer.strip()


def build_prompt(user_request: str, hook_families: list[str], context: str) -> str:
    hook_list = "\n".join([f"{i+1}. {hook}" for i, hook in enumerate(hook_families)])
    pitch_blocks = "\n\n".join(
        [f"{i+1}. Hook Family: {hook}\nPitch: <pitch text only>" for i, hook in enumerate(hook_families)]
    )

    return f"""
You are writing outbound telemarketing opening pitches using only the provided campaign knowledge.

Hard rules:
- Use only the provided campaign knowledge.
- The campaign type must be inferred from the user request and the campaign knowledge.
- Use exactly the requested hook families and no substitutes.
- Do not replace any requested hook family with another hook family.
- If a requested hook family is not supported by the provided knowledge, say so clearly in that pitch slot.
- Do not invent benefits, savings, approvals, government status, or unsupported claims.
- Keep the wording human, smooth, and transfer-friendly.
- Use campaign-specific qualification language when it is supported by the provided knowledge.
- Each pitch must be exactly 2 full sentences.
- Sentence 1 must reflect the requested hook family and the campaign context.
- Sentence 2 must be a complete qualification question that matches the campaign context found in the retrieved knowledge.
- If the campaign is Final Expense, Sentence 2 must use a natural specific qualifier from the provided knowledge, such as:
  - "If I may ask, what is your age?"
  - "Do you currently have any final expense coverage in place?"
  - "Are you already covered for final expense, or are you open to reviewing options?"
- If the campaign is Medicare, Sentence 2 must use a specific qualifier from the provided knowledge, such as confirming Medicare Part A and Part B.
- Do not use vague wording like "brief qualifying question", "one quick question", or "can I ask a question" when the campaign context provides a more specific qualifier.
- Prefer the strongest campaign-specific qualifier available in the retrieved knowledge over generic screening language.
- Do not produce awkward wording such as "Are you familiar with your age?"
- Do not echo instruction wording like "without making hard claims" inside the pitch.
- For Final Expense, prefer plain natural language over abstract phrasing like "securing funds for the future" unless the source clearly supports it.
- Do not invent new unnatural Final Expense qualifiers outside the allowed patterns unless they are clearly supported by the retrieved knowledge.
- Avoid starting every pitch with "Hi, I'm calling".
- Avoid repetitive wording like "just calling", "quick check", and "wanted to check" unless truly needed.
- Output only in the exact format below.
- Do not add explanations before or after the answer.

Requested hook families:
{hook_list}

Output format exactly:

Campaign Type: <short campaign label inferred from context>

{pitch_blocks}

Campaign knowledge:
{context}

User request:
{user_request}

Answer:
""".strip()


def save_output(user_request: str, final_output: str, sources: list[str], hook_families: list[str]):
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_file = OUTPUT_DIR / f"hooked_pitches_{timestamp}.txt"

    with open(output_file, "w", encoding="utf-8") as f:
        f.write("USER REQUEST\n")
        f.write("=" * 80 + "\n")
        f.write(user_request + "\n\n")

        f.write("HOOK FAMILIES USED\n")
        f.write("=" * 80 + "\n")
        for hook in hook_families:
            f.write(f"- {hook}\n")
        f.write("\n")

        f.write("SOURCES USED\n")
        f.write("=" * 80 + "\n")
        for source in sources:
            f.write(f"- {source}\n")
        f.write("\n")

        f.write("GENERATED PITCHES\n")
        f.write("=" * 80 + "\n")
        f.write(final_output)

    print(f"Saved pitch output to: {output_file}")


def main():
    user_request = input("Enter your pitch request: ").strip()
    if not user_request:
        print("No request entered.")
        return

    hook_input = input("Enter hook families separated by commas: ").strip()
    if not hook_input:
        print("No hook families entered.")
        return

    hook_families = [h.strip() for h in hook_input.split(",") if h.strip()]
    if not hook_families:
        print("No valid hook families parsed.")
        return

    print("\nRetrieving context...\n")
    combined_query = user_request + " " + user_request + " " + " ".join(hook_families)
    context, sources = retrieve_context(combined_query, top_k=15)

    print("Sending prompt to local Ollama model...\n")
    prompt = build_prompt(user_request, hook_families, context)

    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    answer = clean_answer(response["message"]["content"])

    print("=" * 100)
    print("HOOK-GUIDED GENERATED PITCH OUTPUT")
    print("=" * 100)
    print(answer)
    print()

    save_output(user_request, answer, sources, hook_families)


if __name__ == "__main__":
    main()
