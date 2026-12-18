import json
from pathlib import Path
from urllib.request import Request, urlopen

from tokenizers import Tokenizer

project_folder = Path(__file__).resolve().parent
output_folder = project_folder / "outputs"

model_name = "qwen2.5:1.5b-instruct-q4_K_M"
num_ctx = 2048
group_size = 4

tokenizer = Tokenizer.from_file(str(project_folder / "tokenizer.json"))


def summarize_notes(notes, instruction, max_output_tokens):
    prompt = f"{instruction}\n\nNotes:\n{notes}"
    prompt_tokens = len(tokenizer.encode(prompt, add_special_tokens=False).ids)

    # leave room for ollama's prompt template
    if prompt_tokens + max_output_tokens + 128 > num_ctx:
        raise SystemExit("The Reduce prompt exceeds the token budget.")

    payload = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
        "options": {
            "num_ctx": num_ctx,
            "temperature": 0,
            "seed": 42,
            "num_predict": max_output_tokens,
        },
    }

    request = Request(
        "http://127.0.0.1:11434/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urlopen(request, timeout=300) as response:
        result = json.load(response)

    if result.get("done_reason") == "length":
        raise SystemExit("A Reduce summary reached its generation limit.")

    summary = result["response"].strip()
    if not summary:
        raise SystemExit("Ollama returned an empty summary.")

    return summary


map_path = output_folder / "map_summaries.json"
map_summaries = json.loads(map_path.read_text(encoding="utf-8"))

if [item["chunk"] for item in map_summaries] != list(range(1, 21)):
    raise SystemExit("Expected 20 Map summaries in chunk order.")

group_summaries = []

# summarize four map outputs at a time
for start in range(0, len(map_summaries), group_size):
    group = map_summaries[start:start + group_size]
    notes = "\n\n".join(item["summary"] for item in group)

    first_chunk = group[0]["chunk"]
    last_chunk = group[-1]["chunk"]
    print(f"Reducing chunks {first_chunk}–{last_chunk}...", flush=True)

    group_summary = summarize_notes(
        notes,
        "Write exactly two short English sentences about these notes. "
        "In the first sentence, state the main issue. "
        "In the second sentence, state the main finding or proposal. "
        "Use only facts from the notes.",
        max_output_tokens=300,
    )
    group_summaries.append(group_summary)

combined_notes = "\n\n".join(group_summaries)
group_path = output_folder / "group_summaries.txt"
group_path.write_text(combined_notes + "\n", encoding="utf-8")

# combine the five group summaries into one final summary
print("\nWriting the final summary...", flush=True)
final_summary = summarize_notes(
    combined_notes,
    "Write a clear English summary of the report in about 180 words. "
    "Explain the problem, the proposals, and their main differences. "
    "Describe legislative proposals as proposals. "
    "Use only facts from the notes. Return only the summary.",
    max_output_tokens=350,
)

final_path = output_folder / "final_summary.txt"
final_path.write_text(final_summary + "\n", encoding="utf-8")

print("\nFinal summary")
print(final_summary)
print(f"\nSaved to {final_path}")