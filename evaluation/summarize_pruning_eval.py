import argparse
import csv
import json
from pathlib import Path
from statistics import mean


DRIVELMMO1_METRICS = [
    "Risk Assessment Accuracy",
    "Traffic Rule Adherence",
    "Scene Awareness & Object Understanding",
    "Relevance",
    "Missing Details",
    "Overall Score",
]

PRUNE2DRIVE_REFERENCES = {
    "p2d_paper_25pct": {
        "method": "Prune2Drive paper",
        "budget": "retain 64/image",
        "keep_ratio": 0.25,
        "Risk Assessment Accuracy": 69.28,
        "Traffic Rule Adherence": 75.84,
        "Scene Awareness & Object Understanding": 70.99,
        "Relevance": 75.64,
        "Missing Details": 66.95,
        "Overall Score": 69.3,
    },
    "p2d_paper_10pct": {
        "method": "Prune2Drive paper",
        "budget": "retain 25/image",
        "keep_ratio": 0.10,
        "Risk Assessment Accuracy": 68.34,
        "Traffic Rule Adherence": 74.92,
        "Scene Awareness & Object Understanding": 69.86,
        "Relevance": 74.54,
        "Missing Details": 66.34,
        "Overall Score": 68.3,
    },
    "p2d_paper_vanilla": {
        "method": "Vanilla DriveLMM-o1 paper",
        "budget": "1536 tokens",
        "keep_ratio": 1.0,
        "Risk Assessment Accuracy": 73.01,
        "Traffic Rule Adherence": 80.89,
        "Scene Awareness & Object Understanding": 75.99,
        "Relevance": 80.25,
        "Missing Details": 72.22,
        "Overall Score": 74.2,
    },
}


def _load_json(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _safe_mean(values):
    values = [float(value) for value in values if value is not None]
    return mean(values) if values else None


def _fmt(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return f"{float(value):.3f}"


def _prediction_by_id(predictions):
    result = {}
    for item in predictions or []:
        item_id = item.get("id") or item.get("idx")
        if item_id:
            result[item_id] = item
    return result


def summarize_run(name, eval_path, predictions_path=None, reference_key=None):
    eval_items = _load_json(eval_path)
    predictions = _load_json(predictions_path) if predictions_path else None
    predictions_by_id = _prediction_by_id(predictions)

    summary = {
        "name": name,
        "num_items": len(eval_items),
        "reference": reference_key or "",
    }
    for metric in DRIVELMMO1_METRICS:
        summary[metric] = _safe_mean(item.get(metric) for item in eval_items)

    mcq_values = [item.get("mcq") for item in eval_items if item.get("mcq") != -1]
    summary["Final Answer Accuracy"] = _safe_mean(mcq_values)

    routing_items = []
    if predictions_by_id:
        for item in eval_items:
            item_id = item.get("id")
            pred = predictions_by_id.get(item_id, {})
            routing = pred.get("routing")
            if routing:
                routing_items.append(routing)

    if routing_items:
        summary["mean_keep_ratio"] = _safe_mean(r.get("total_keep_ratio") for r in routing_items)
        summary["mean_tokens_before"] = _safe_mean(r.get("tokens_before") for r in routing_items)
        summary["mean_tokens_after"] = _safe_mean(r.get("tokens_after") for r in routing_items)
        summary["min_keep_ratio"] = min(float(r.get("total_keep_ratio")) for r in routing_items)
        summary["max_keep_ratio"] = max(float(r.get("total_keep_ratio")) for r in routing_items)
    else:
        summary["mean_keep_ratio"] = None
        summary["mean_tokens_before"] = None
        summary["mean_tokens_after"] = None
        summary["min_keep_ratio"] = None
        summary["max_keep_ratio"] = None

    if reference_key:
        reference = PRUNE2DRIVE_REFERENCES[reference_key]
        summary["delta_overall_vs_reference"] = (
            summary["Overall Score"] - reference["Overall Score"]
            if summary["Overall Score"] is not None
            else None
        )
        summary["delta_risk_vs_reference"] = (
            summary["Risk Assessment Accuracy"] - reference["Risk Assessment Accuracy"]
            if summary["Risk Assessment Accuracy"] is not None
            else None
        )
    else:
        summary["delta_overall_vs_reference"] = None
        summary["delta_risk_vs_reference"] = None

    return summary


def write_csv(rows, path):
    fieldnames = [
        "name",
        "reference",
        "num_items",
        "mean_keep_ratio",
        "mean_tokens_before",
        "mean_tokens_after",
        "Risk Assessment Accuracy",
        "Traffic Rule Adherence",
        "Scene Awareness & Object Understanding",
        "Relevance",
        "Missing Details",
        "Overall Score",
        "Final Answer Accuracy",
        "delta_overall_vs_reference",
        "delta_risk_vs_reference",
    ]
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def write_markdown(rows, path):
    headers = [
        "Run",
        "Ref",
        "N",
        "Keep",
        "Tokens",
        "Risk",
        "Traffic",
        "Scene/Object",
        "Relevance",
        "Missing",
        "Overall",
        "Final Acc",
        "Delta Overall",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        tokens = ""
        if row.get("mean_tokens_before") is not None:
            tokens = f"{row['mean_tokens_after']:.1f}/{row['mean_tokens_before']:.1f}"
        values = [
            row.get("name", ""),
            row.get("reference", ""),
            row.get("num_items", ""),
            _fmt(row.get("mean_keep_ratio")),
            tokens,
            _fmt(row.get("Risk Assessment Accuracy")),
            _fmt(row.get("Traffic Rule Adherence")),
            _fmt(row.get("Scene Awareness & Object Understanding")),
            _fmt(row.get("Relevance")),
            _fmt(row.get("Missing Details")),
            _fmt(row.get("Overall Score")),
            _fmt(row.get("Final Answer Accuracy")),
            _fmt(row.get("delta_overall_vs_reference")),
        ]
        lines.append("| " + " | ".join(str(value) for value in values) + " |")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_run_specs(run_specs):
    runs = []
    for spec in run_specs:
        parts = spec.split(":")
        if len(parts) not in {2, 3, 4}:
            raise ValueError(
                "--run must be name:eval_json[:predictions_json[:reference_key]]"
            )
        name, eval_json = parts[:2]
        predictions_json = parts[2] if len(parts) >= 3 and parts[2] else None
        reference_key = parts[3] if len(parts) == 4 and parts[3] else None
        if reference_key and reference_key not in PRUNE2DRIVE_REFERENCES:
            raise ValueError(f"Unknown reference key: {reference_key}")
        runs.append((name, eval_json, predictions_json, reference_key))
    return runs


def main():
    parser = argparse.ArgumentParser(
        description="Summarize DriveLMM-o1 GPT eval outputs in a Prune2Drive-style table."
    )
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        help="name:eval_json[:predictions_json[:reference_key]]",
    )
    parser.add_argument("--out-json", default="results/pruning_eval_summary.json")
    parser.add_argument("--out-csv", default="results/pruning_eval_summary.csv")
    parser.add_argument("--out-md", default="results/pruning_eval_summary.md")
    args = parser.parse_args()

    rows = [
        summarize_run(name, eval_json, predictions_json, reference_key)
        for name, eval_json, predictions_json, reference_key in parse_run_specs(args.run)
    ]

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    write_csv(rows, args.out_csv)
    write_markdown(rows, args.out_md)
    print(f"Wrote {args.out_json}")
    print(f"Wrote {args.out_csv}")
    print(f"Wrote {args.out_md}")


if __name__ == "__main__":
    main()
