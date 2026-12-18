# NLP Project III — Long Document Summarization

This project summarizes an English report on online piracy using a local Ollama model. It compares Map-Reduce with a baseline that reads only the beginning of the report.

## Data and model

- Dataset: [GovReport](https://huggingface.co/datasets/kmfoda/gov_report), `train` split, row index `4202` (zero-based).
- Report: [CRS R42112 — Online Copyright Infringement and Counterfeiting](https://www.everycrsreport.com/reports/R42112.html).
- Model: `qwen2.5:1.5b-instruct-q4_K_M`.
- Document length: 15,619 tokens.
- Context window: 2,048 tokens.
- Main experiment: 900-token chunk limit, 20 chunks.
- Baseline input: the first 1,264 tokens.
- Temperature: `0`. Seed: `42`.

## Run on Windows

Set `test_only = False` in `project.py` to generate all 20 Map summaries. Start Ollama and run these commands from the project folder:

```powershell
py -m pip install -r requirements.txt
ollama pull qwen2.5:1.5b-instruct-q4_K_M
py .\project.py
py .\reduce.py
py .\final_summary.py
py .\baseline.py
py .\evaluate.py
```

`reduce.py` saves the group summaries before attempting the final generation. If that generation reaches its token limit, continue with `final_summary.py`. The reported results use the final summary from `final_summary.py`.

## Main results

| Method | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 |
| --- | ---: | ---: | ---: |
| Map-Reduce | 0.4766 | 0.1439 | 0.1935 |
| Truncated baseline | 0.3931 | 0.1622 | 0.1919 |

The main experiment uses the human-written GovReport reference. See [the project report](report.pdf) for the method and error analysis.

## Live demo

```powershell
py .\demo.py --chunk-size 300
py .\demo.py --chunk-size 450
```

Both runs use the same 1,072-token excerpt and the same AI-assisted demo reference.

| Chunk limit | Chunks | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 |
| --- | ---: | ---: | ---: | ---: |
| 300 tokens | 4 | 0.2692 | 0.1160 | 0.1758 |
| 450 tokens | 3 | 0.2470 | 0.0803 | 0.1434 |