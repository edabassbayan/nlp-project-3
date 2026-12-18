import json
from urllib.request import Request, urlopen
import re
from pathlib import Path
from urllib.request import urlretrieve

from tokenizers import Tokenizer

project_folder = Path(__file__).resolve().parent
document_path = project_folder / "data" / "document.txt"
tokenizer_path = project_folder / "tokenizer.json"

tokenizer_url = (
    "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/resolve/"
    "989aa7980e4cf806f80c7fef2b1adb7bc71aa306/tokenizer.json"
)

num_ctx = 2048

# download the tokenizer on the first run
if not tokenizer_path.exists():
    print("Downloading the tokenizer...")
    urlretrieve(tokenizer_url, tokenizer_path)

# read the report and turn it into tokens
document = document_path.read_text(encoding="utf-8").strip()
tokenizer = Tokenizer.from_file(str(tokenizer_path))
tokens = tokenizer.encode(document, add_special_tokens=False)

print(f"Document tokens: {len(tokens.ids)}")
print(f"Configured context (num_ctx): {num_ctx}")

def count_tokens(text):
    return len(tokenizer.encode(text, add_special_tokens=False).ids)


def split_chunks(text, max_tokens):
    chunks = []
    current_chunk = ""

    # split the document at blank lines
    for block in text.split("\n\n"):
        block = block.strip()
        if not block:
            continue

        # split a long block into sentences
        parts = [block]
        if count_tokens(block) > max_tokens:
            parts = re.split(r"(?<=[.!?])\s+", block)

        for part in parts:
            if count_tokens(part) > max_tokens:
                raise ValueError("A sentence is too long for the chunk limit.")

            # check if the next part fits in the current chunk
            candidate = f"{current_chunk}\n\n{part}" if current_chunk else part

            if count_tokens(candidate) <= max_tokens:
                current_chunk = candidate
            else:
                chunks.append(current_chunk)
                current_chunk = part

    # save the last chunk
    if current_chunk:
        chunks.append(current_chunk)

    return chunks


chunk_size = 900
chunks = split_chunks(document, chunk_size)

print(f"\nChunk size limit: {chunk_size}")
print(f"Number of chunks: {len(chunks)}")

for index, chunk in enumerate(chunks, start=1):
    print(f"Chunk {index}: {count_tokens(chunk)} tokens")

print("\nFirst chunk preview:")
print(chunks[0][:400])

model_name = "qwen2.5:1.5b-instruct-q4_K_M"
ollama_url = "http://127.0.0.1:11434/api/generate"


def summarize_chunk(chunk):
    prompt = (
    f"Report excerpt:\n{chunk}\n\n"
    "Write exactly two short English sentences summarizing this excerpt. "
    "Focus on the main finding and any key proposal mentioned. "
    "Use only information from the excerpt. "
    "Attribute estimates to their sources and describe proposed laws as proposals. "
    "Stop after the second sentence.\n\n"
    "Summary:"
)

    payload = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
        "options": {
            "num_ctx": num_ctx,
            "temperature": 0,
            "seed": 42,
            "num_predict": 300,
        },
    }

    request = Request(
        ollama_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urlopen(request, timeout=300) as response:
        result = json.load(response)

    if result.get("done_reason") == "length":
        print("Warning: the summary reached the generation limit.", flush=True)
    return result["response"].strip()


test_only = False
selected_chunks = chunks[:1] if test_only else chunks

output_folder = project_folder / "outputs"
output_folder.mkdir(exist_ok=True)

file_name = "map_test.json" if test_only else "map_summaries.json"
output_path = output_folder / file_name
map_summaries = []

for index, chunk in enumerate(selected_chunks, start=1):
    print(f"\nSummarizing chunk {index}/{len(selected_chunks)}...", flush=True)
    summary = summarize_chunk(chunk)

    print(summary, flush=True)
    map_summaries.append({"chunk": index, "summary": summary})

    # save progress after each chunk
    output_path.write_text(
        json.dumps(map_summaries, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

print(f"\nSaved {len(map_summaries)} summaries to {output_path}")