import json
from pathlib import Path
from urllib.request import Request, urlopen

from tokenizers import Tokenizer

project_folder = Path(__file__).resolve().parent
document = (project_folder / "data" / "document.txt").read_text(
    encoding="utf-8"
).strip()
tokenizer = Tokenizer.from_file(str(project_folder / "tokenizer.json"))

num_ctx = 2048
max_output_tokens = 600
template_margin = 128

instruction = (
    "Write one concise English paragraph summarizing the report. "
    "Cover the online piracy problem and the main differences between "
    "PROTECT IP, SOPA, and the OPEN Act where the excerpt supports them. "
    "Describe the bills as proposals. Use only facts from the excerpt.\n\n"
    "Summary:"
)

encoded = tokenizer.encode(document, add_special_tokens=False)

# keep the largest prefix that fits with the instruction and output budget
prefix_size = min(len(encoded.ids), num_ctx - max_output_tokens - template_margin)
while prefix_size > 0:
    end = encoded.offsets[prefix_size - 1][1]
    excerpt = document[:end].rstrip()
    prompt = f"Report excerpt:\n{excerpt}\n\n{instruction}"
    prompt_tokens = len(tokenizer.encode(prompt, add_special_tokens=False).ids)

    if prompt_tokens + max_output_tokens + template_margin <= num_ctx:
        break

    prefix_size -= 1

if prefix_size == 0:
    raise SystemExit("No document excerpt fits in the context window.")

excerpt_tokens = len(tokenizer.encode(excerpt, add_special_tokens=False).ids)
print(f"Baseline source: {excerpt_tokens} tokens", flush=True)
print("Writing the baseline summary...", flush=True)

payload = {
    "model": "qwen2.5:1.5b-instruct-q4_K_M",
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
print(f"Ollama stop reason: {result.get('done_reason')}")
print(summary)

if result.get("done_reason") == "length" or not summary:
    raise SystemExit("The baseline summary is incomplete or empty.")

output_folder = project_folder / "outputs"
output_folder.mkdir(exist_ok=True)
(output_folder / "baseline_source.txt").write_text(
    excerpt + "\n", encoding="utf-8"
)
baseline_path = output_folder / "baseline_summary.txt"
baseline_path.write_text(summary + "\n", encoding="utf-8")
print(f"\nSaved to {baseline_path}")