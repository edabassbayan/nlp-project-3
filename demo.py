import argparse
import json
import re
from pathlib import Path
from urllib.request import Request, urlopen

from rouge_score import rouge_scorer
from tokenizers import Tokenizer

folder = Path(__file__).resolve().parent
data_folder = folder / "data"
tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))

model_name = "qwen2.5:1.5b-instruct-q4_K_M"
num_ctx = 2048

parser = argparse.ArgumentParser()
parser.add_argument("--prepare", action="store_true")
parser.add_argument("--chunk-size", type=int, choices=[300, 450], default=300)
args = parser.parse_args()


def count_tokens(text):
    return len(tokenizer.encode(text, add_special_tokens=False).ids)


def split_chunks(text, limit):
    chunks = []
    current = ""

    for block in text.split("\n\n"):
        block = block.strip()
        if not block:
            continue

        parts = [block]
        if count_tokens(block) > limit:
            parts = re.split(r"(?<=[.!?])\s+", block)

        for part in parts:
            if count_tokens(part) > limit:
                raise SystemExit("A sentence exceeds the chunk size.")

            candidate = f"{current}\n\n{part}" if current else part
            if count_tokens(candidate) > limit:
                chunks.append(current)
                current = part
            else:
                current = candidate

    if current:
        chunks.append(current)

    return chunks


def generate(prompt, max_output_tokens):
    if count_tokens(prompt) + max_output_tokens + 128 > num_ctx:
        raise SystemExit("The prompt exceeds the context budget.")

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

    summary = result["response"].strip()
    if not summary:
        raise SystemExit("Ollama returned an empty summary.")

    if result.get("done_reason") == "length":
        print("Warning: generation reached its token limit.", flush=True)

    return summary


document = (data_folder / "document.txt").read_text(encoding="utf-8").strip()
demo_path = data_folder / "demo_document.txt"
reference_path = data_folder / "demo_reference.txt"

print(f"Full document: {count_tokens(document)} tokens", flush=True)
print(f"Context window: {num_ctx} tokens", flush=True)

if args.prepare:
    # keep enough of the opening for at least three chunks
    demo_text = "\n\n".join(split_chunks(document, 450)[:3])
    demo_path.write_text(demo_text + "\n", encoding="utf-8")
    print(f"Saved demo excerpt: {count_tokens(demo_text)} tokens")
    raise SystemExit(0)

if not demo_path.exists() or not reference_path.exists():
    raise SystemExit("Prepare the demo excerpt and its reference first.")

demo_text = demo_path.read_text(encoding="utf-8").strip()
reference = reference_path.read_text(encoding="utf-8").strip()
if not reference:
    raise SystemExit("Write the human reference in demo_reference.txt first.")

chunks = split_chunks(demo_text, args.chunk_size)
print(f"Demo excerpt: {count_tokens(demo_text)} tokens", flush=True)
print(f"Chunk size: {args.chunk_size} | Chunks: {len(chunks)}", flush=True)

notes = []
for index, chunk in enumerate(chunks, start=1):
    print(f"\nMap {index}/{len(chunks)} ({count_tokens(chunk)} tokens)", flush=True)
    summary = generate(
        f"Report excerpt:\n{chunk}\n\n"
        "Summarize this excerpt in two short English sentences. "
        "Use only facts in the excerpt. Describe bills as proposals.\n\nSummary:",
        max_output_tokens=180,
    )
    print(summary, flush=True)
    notes.append(summary)

print("\nReduce: writing the final summary...", flush=True)
combined_notes = "\n\n".join(notes)
final_summary = generate(
    f"Notes:\n{combined_notes}\n\n"
    "Combine these notes into one short English paragraph. "
    "Use only information from the notes. Avoid repeating sentences.\n\nSummary:",
    max_output_tokens=400,
)
print(final_summary)

scorer = rouge_scorer.RougeScorer(
    ["rouge1", "rouge2", "rougeL"],
    use_stemmer=True,
)
print("\nROUGE F1")
for metric, score in scorer.score(reference, final_summary).items():
    print(f"{metric}: {score.fmeasure:.4f}")