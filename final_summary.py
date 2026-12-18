import json
from pathlib import Path
from urllib.request import Request, urlopen

from tokenizers import Tokenizer

project_folder = Path(__file__).resolve().parent
output_folder = project_folder / "outputs"

notes_path = output_folder / "group_summaries.txt"
notes = notes_path.read_text(encoding="utf-8").strip()

if not notes:
    raise SystemExit("The group summaries file is empty.")

prompt = (
    f"Report notes:\n{notes}\n\n"
    "Write one concise English paragraph summarizing the report. "
    "Cover the online piracy problem and the main differences between "
    "PROTECT IP, SOPA, and the OPEN Act where the notes support them. "
    "Describe the bills as proposals. Use only facts from the notes.\n\n"
    "Summary:"
)

num_ctx = 2048
tokenizer = Tokenizer.from_file(str(project_folder / "tokenizer.json"))
prompt_tokens = len(tokenizer.encode(prompt, add_special_tokens=False).ids)

# reserve space for ollama's prompt template
max_output_tokens = min(600, num_ctx - prompt_tokens - 128)
if max_output_tokens < 350:
    raise SystemExit("The saved notes leave too little room for the final summary.")

print(f"Writing the final summary (limit: {max_output_tokens} tokens)...", flush=True)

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
print(f"\nOllama stop reason: {result.get('done_reason')}")
print(summary)

if result.get("done_reason") == "length" or not summary:
    raise SystemExit("The final summary is incomplete or empty.")

final_path = output_folder / "final_summary.txt"
final_path.write_text(summary + "\n", encoding="utf-8")
print(f"\nSaved to {final_path}")