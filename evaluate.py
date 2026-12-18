from pathlib import Path

from rouge_score import rouge_scorer

project_folder = Path(__file__).resolve().parent
reference_path = project_folder / "data" / "reference.txt"
summary_path = project_folder / "outputs" / "final_summary.txt"

reference = reference_path.read_text(encoding="utf-8").strip()
summary = summary_path.read_text(encoding="utf-8").strip()

scorer = rouge_scorer.RougeScorer(
    ["rouge1", "rouge2", "rougeL"],
    use_stemmer=True,
)

scores = scorer.score(reference, summary)

print("Map-Reduce summary scores (F1)")
for metric, score in scores.items():
    print(f"{metric}: {score.fmeasure:.4f}")

baseline_path = project_folder / "outputs" / "baseline_summary.txt"
baseline = baseline_path.read_text(encoding="utf-8").strip()
baseline_scores = scorer.score(reference, baseline)

print("\nMetric   Map-Reduce   Baseline")
for metric in scores:
    map_f1 = scores[metric].fmeasure
    baseline_f1 = baseline_scores[metric].fmeasure
    print(f"{metric:<8} {map_f1:>10.4f} {baseline_f1:>10.4f}")    