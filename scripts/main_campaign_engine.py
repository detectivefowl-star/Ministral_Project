from pathlib import Path
from datetime import datetime
from sentence_transformers import SentenceTransformer
import chromadb
import ollama

BASE_DIR = Path("C:/Ministral_Project")
CHROMA_DIR = str(BASE_DIR / "data" / "embeddings")
OUTPUT_DIR = BASE_DIR / "outputs"

EMBED_MODEL = "all-MiniLM-L6-v2"
COLLECTION_NAME = "campaign_chunks"
OLLAMA_MODEL = "deepseek-r1:8b"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR / "analyses").mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR / "pitches").mkdir(parents=True, exist_ok=True)

DEFAULT_REBUTTALS = [
    "Not interested",
    "About",
    "Calling from",
    "How did you get this number",
    "Busy",
    "Call later",
    "Is this about insurance",
    "Already have",
    "Don't need it",
    "Is it a sales call",
    "Don't give information over phone",
    "Too many calls",
    "Can't understand you",
    "Are you a robot",
    "Already planned a funeral",
    "Still healthy",
    "Too young",
    "Too old",
    "Family will handle it",
    "Need to think about it",
    "Have to ask family",
    "Don't handle finance",
    "Can you mail information",
    "No response",
    "Hesitant to disclose"
]


def retrieve_context(query: str, top_k: int = 18):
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
        "</think>",
        "<think>",
        "Okay, here is",
        "using the provided campaign knowledge",
        "adhering strictly to the rules",
        "Can't find what you're looking for?"
    ]
    for phrase in bad_phrases:
        answer = answer.replace(phrase, "")
    return answer.strip()


def save_output(folder_name: str, prefix: str, user_request: str, final_output: str, sources: list[str]):
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_file = OUTPUT_DIR / folder_name / f"{prefix}_{timestamp}.txt"

    with open(output_file, "w", encoding="utf-8") as f:
        f.write("USER REQUEST\n")
        f.write("=" * 80 + "\n")
        f.write(user_request + "\n\n")

        f.write("SOURCES USED\n")
        f.write("=" * 80 + "\n")
        for source in sources:
            f.write(f"- {source}\n")
        f.write("\n")

        f.write("OUTPUT\n")
        f.write("=" * 80 + "\n")
        f.write(final_output)

    print(f"Saved output to: {output_file}")


def infer_campaign_label(user_request: str, context: str) -> str:
    request_text = user_request.lower()
    context_text = context.lower()

    if "final expense" in request_text:
        return "Final Expense"
    if "medicare" in request_text:
        return "Medicare"
    if "med alert" in request_text:
        return "Med Alert"
    if "auto insurance" in request_text:
        return "Auto Insurance"
    if "mva" in request_text or "motor vehicle" in request_text:
        return "MVA"

    if "final expense" in context_text:
        return "Final Expense"
    if "medicare" in context_text:
        return "Medicare"

    return "Generic Campaign"


def build_pitch_pack_prompt(
    user_request: str,
    campaign_label: str,
    hook_families: list[str],
    rebuttals: list[str],
    context: str,
    variant_seed: int
) -> str:
    hook_list = "\n".join([f"{i+1}. {hook}" for i, hook in enumerate(hook_families)])
    rebuttal_list = "\n".join([f"- {r}" for r in rebuttals])

    pitch_blocks = []
    for i, hook in enumerate(hook_families, start=1):
        pitch_blocks.append(
f"""{i}. Hook Family: {hook}
Main Pitch: <2 to 4 sentence pitch, make this batch distinct from previous batches using fresh wording>

Rebuttals:
- Not interested: <response>
- About: <response>
- Calling from: <response>
- How did you get this number: <response>
- Busy: <response>
- Call later: <response>
- Is this about insurance: <response>
- Already have: <response>
- Don't need it: <response>
- Is it a sales call: <response>
- Don't give information over phone: <response>
- Too many calls: <response>
- Can't understand you: <response>
- Are you a robot: <response>
- Already planned a funeral: <response>
- Still healthy: <response>
- Too young: <response>
- Too old: <response>
- Family will handle it: <response>
- Need to think about it: <response>
- Have to ask family: <response>
- Don't handle finance: <response>
- Can you mail information: <response>
- No response: <response>
- Hesitant to disclose: <response>"""
        )

    output_structure = "\n\n".join(pitch_blocks)

    return f"""
You are writing a campaign pitch pack using only the provided campaign knowledge.

Hard rules:
- Use only the provided campaign knowledge.
- Campaign label: {campaign_label}
- Use exactly the requested hook families and no substitutes.
- Do not invent unsupported benefits, savings, approvals, or claims.
- Keep the wording human, smooth, and transfer-friendly.
- Main pitch should sound like real outbound telemarketing.
- Use campaign-specific qualification wording when supported by the retrieved knowledge.
- Rebuttals must be short, usable, and natural.
- Rebuttals should redirect gently back to the qualification goal when appropriate.
- Do not make rebuttals too long.
- This is batch number {variant_seed}. Make this batch noticeably different in wording from earlier batches while keeping the same campaign and hook families.
- Do not output explanations before or after the answer.
- Output only in the exact format below.

Requested hook families:
{hook_list}

Required rebuttal categories:
{rebuttal_list}

Output format exactly:

Campaign Type: {campaign_label}

{output_structure}

Campaign knowledge:
{context}

User request:
{user_request}

Answer:
""".strip()


def build_research_prompt(user_request: str, context: str) -> str:
    return f"""
You are a campaign intelligence analyst working only from the provided campaign knowledge.

Hard rules:
- Use only the provided campaign knowledge.
- Summarize the most useful findings for the user's request.
- Highlight patterns, wording ideas, qualification logic, and notable campaign observations.
- Do not invent performance claims or campaign facts not present in the context.
- Keep the answer practical and organized.

Output format exactly:

Task Type: Research Summary

Summary:
<2 to 4 sentences>

Key Findings:
- <finding>
- <finding>
- <finding>
- <finding>

Useful Applications:
- <application>
- <application>
- <application>

Campaign knowledge:
{context}

User request:
{user_request}

Answer:
""".strip()


def build_stats_prompt(user_request: str, context: str) -> str:
    return f"""
You are a campaign performance analyst working only from the provided campaign knowledge.

Hard rules:
- Use only the provided campaign knowledge.
- Identify what looks most relevant in the available stats or structured campaign records.
- If the available stats are incomplete, dirty, or unclear, say so directly.
- Do not invent performance numbers.
- Keep the answer practical and concise.

Output format exactly:

Task Type: Campaign Stats Review

Summary:
<2 to 4 sentences>

What Appears Strongest:
- <point>
- <point>
- <point>

What Looks Weak or Unclear:
- <point>
- <point>
- <point>

Recommended Next Checks:
- <check>
- <check>
- <check>

Campaign knowledge:
{context}

User request:
{user_request}

Answer:
""".strip()


def run_llm(prompt: str) -> str:
    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[{"role": "user", "content": prompt}]
    )
    return clean_answer(response["message"]["content"])


def main():
    print("Choose mode:")
    print("1 = Generate pitch pack with rebuttals")
    print("2 = Summarize research / documents")
    print("3 = Review campaign stats")
    mode = input("Enter mode number: ").strip()

    user_request = input("Enter your request: ").strip()
    if not user_request:
        print("No request entered.")
        return

    if mode == "1":
        hook_input = input("Enter up to 5 hook families separated by commas: ").strip()
        if not hook_input:
            print("No hook families entered.")
            return

        hook_families = [h.strip() for h in hook_input.split(",") if h.strip()]
        if not hook_families:
            print("No valid hook families parsed.")
            return

        if len(hook_families) > 5:
            hook_families = hook_families[:5]
            print("More than 5 hooks entered. Using first 5 only.")

        print("\nRetrieving context...\n")
        combined_query = user_request + " " + user_request + " " + " ".join(hook_families) + " rebuttals objections pitch scripts"
        context, sources = retrieve_context(combined_query, top_k=18)

        campaign_label = infer_campaign_label(user_request, context)

        batch_number = 1
        while True:
            print(f"Sending prompt to local Ollama model for batch {batch_number}...\n")
            prompt = build_pitch_pack_prompt(
                user_request=user_request,
                campaign_label=campaign_label,
                hook_families=hook_families,
                rebuttals=DEFAULT_REBUTTALS,
                context=context,
                variant_seed=batch_number
            )
            answer = run_llm(prompt)

            print("=" * 100)
            print(f"PITCH PACK OUTPUT - BATCH {batch_number}")
            print("=" * 100)
            print(answer)
            print()

            save_output("pitches", f"campaign_pitch_pack_batch_{batch_number}", user_request, answer, sources)

            more = input("Generate 5 more for the same request? (y/n): ").strip().lower()
            if more != "y":
                break

            batch_number += 1

    elif mode == "2":
        print("\nRetrieving context...\n")
        context, sources = retrieve_context(user_request + " research documents analysis summary", top_k=15)

        print("Sending prompt to local Ollama model...\n")
        prompt = build_research_prompt(user_request, context)
        answer = run_llm(prompt)

        print("=" * 100)
        print("RESEARCH SUMMARY OUTPUT")
        print("=" * 100)
        print(answer)
        print()

        save_output("analyses", "research_summary", user_request, answer, sources)

    elif mode == "3":
        print("\nRetrieving context...\n")
        context, sources = retrieve_context(user_request + " stats csv performance results best worst", top_k=15)

        print("Sending prompt to local Ollama model...\n")
        prompt = build_stats_prompt(user_request, context)
        answer = run_llm(prompt)

        print("=" * 100)
        print("STATS REVIEW OUTPUT")
        print("=" * 100)
        print(answer)
        print()

        save_output("analyses", "stats_review", user_request, answer, sources)

    else:
        print("Invalid mode. Use 1, 2, or 3.")


if __name__ == "__main__":
    main()
