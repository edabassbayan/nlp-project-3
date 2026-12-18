\# NLP Project III — Long Document Summarization



This project summarizes an English report about online piracy using a local

Ollama model. It compares Map-Reduce summarization with a baseline that reads

only the beginning of the report.



\## Data and model



\- Dataset: GovReport, `train` split, row index `4202` (zero-based).

\- Report: CRS R42112, \*Online Copyright Infringement and Counterfeiting\*.

\- Model: `qwen2.5:1.5b-instruct-q4\_K\_M`.

\- Document length: 15,619 tokens.

\- Context window: 2,048 tokens.

\- Main experiment: 900-token chunk limit, 20 chunks.

\- Baseline input: the first 1,264 tokens.

\- Temperature: `0`. Seed: `42`.



Dataset: https://huggingface.co/datasets/kmfoda/gov\_report



\## Run on Windows



```powershell

py -m pip install -r requirements.txt

ollama pull qwen2.5:1.5b-instruct-q4\_K\_M

py .\\project.py

py .\\reduce.py

py .\\baseline.py

py .\\evaluate.py

```



Set `test\_only = False` in `project.py` to generate all 20 Map summaries.

If the final generation in `reduce.py` reaches its token limit after saving

`outputs/group\_summaries.txt`, run `py .\\final\_summary.py` before evaluation.

The reported Map-Reduce result uses the final summary from that script.



\## Main results



| Method | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 |

|---|---:|---:|---:|

| Map-Reduce | 0.4766 | 0.1439 | 0.1935 |

| Truncated baseline | 0.3931 | 0.1622 | 0.1919 |



The main experiment uses the human-written GovReport reference.



\## Live demo



```powershell

py .\\demo.py --chunk-size 300

py .\\demo.py --chunk-size 450

```



Both runs use the same 1,072-token excerpt and the same AI-assisted demo

reference. The 300-token run produced four chunks and the 450-token run

produced three chunks.

