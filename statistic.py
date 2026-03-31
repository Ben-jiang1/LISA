"""Compute POPE metrics from question/answer JSONL files.

POPE is a yes/no classification benchmark. The question file contains ground-truth
labels ("yes"/"no"). The answers file contains model predictions (commonly
"Yes"/"No"), one JSON object per line.

This script computes:
- Accuracy
- Precision / Recall / F1 (treating "yes" as the positive class)
- TP / FP / TN / FN counts
- Coverage (how many questions have predictions)
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PopeMetrics:
	total_questions: int
	answered: int
	evaluated: int
	tp: int
	fp: int
	tn: int
	fn: int
	accuracy: float
	precision: float
	recall: float
	f1: float


_NON_WORD_RE = re.compile(r"[^\w]+", re.UNICODE)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
	items: list[dict[str, Any]] = []
	with path.open("r", encoding="utf-8") as f:
		for line_no, line in enumerate(f, start=1):
			line = line.strip()
			if not line:
				continue
			try:
				obj = json.loads(line)
			except json.JSONDecodeError as e:
				raise ValueError(f"Invalid JSON at {path} line {line_no}: {e}") from e
			if not isinstance(obj, dict):
				raise ValueError(f"Expected JSON object at {path} line {line_no}, got {type(obj)}")
			items.append(obj)
	return items


def _normalize_yes_no(value: Any) -> bool | None:
	"""Return True for yes, False for no, None for unknown/ambiguous."""
	if value is None:
		return None

	if isinstance(value, bool):
		return value

	if not isinstance(value, str):
		value = str(value)

	text = value.strip().lower()
	if text in {"yes", "y", "true", "1"}:
		return True
	if text in {"no", "n", "false", "0"}:
		return False

	# Robust parsing for longer generations like "Yes, ..." or "No.".
	words = [w for w in _NON_WORD_RE.split(text) if w]
	has_yes = "yes" in words
	has_no = "no" in words
	if has_yes and not has_no:
		return True
	if has_no and not has_yes:
		return False
	return None


def compute_pope_metrics(question_file: Path, answers_file: Path) -> tuple[PopeMetrics, dict[str, int]]:
	questions = _load_jsonl(question_file)
	answers = _load_jsonl(answers_file)

	qid_to_label: dict[int, bool] = {}
	duplicate_questions = 0
	invalid_question_rows = 0
	for row in questions:
		qid_raw = row.get("question_id")
		label_raw = row.get("label")

		try:
			qid = int(qid_raw)
		except Exception:
			invalid_question_rows += 1
			continue

		label = _normalize_yes_no(label_raw)
		if label is None:
			invalid_question_rows += 1
			continue

		if qid in qid_to_label:
			duplicate_questions += 1
		qid_to_label[qid] = label

	qid_to_pred: dict[int, bool] = {}
	duplicate_answers = 0
	invalid_answer_rows = 0
	for row in answers:
		qid_raw = row.get("question_id")
		pred_raw = row.get("text")

		try:
			qid = int(qid_raw)
		except Exception:
			invalid_answer_rows += 1
			continue

		pred = _normalize_yes_no(pred_raw)
		if pred is None:
			invalid_answer_rows += 1
			continue

		if qid in qid_to_pred:
			duplicate_answers += 1
		# Keep the last prediction for resumed runs.
		qid_to_pred[qid] = pred

	total_questions = len(qid_to_label)
	answered = len(qid_to_pred)

	tp = fp = tn = fn = 0
	evaluated = 0

	for qid, label in qid_to_label.items():
		pred = qid_to_pred.get(qid)
		if pred is None:
			continue
		evaluated += 1
		if pred and label:
			tp += 1
		elif pred and not label:
			fp += 1
		elif (not pred) and (not label):
			tn += 1
		else:
			fn += 1

	accuracy = (tp + tn) / evaluated if evaluated else 0.0
	precision = tp / (tp + fp) if (tp + fp) else 0.0
	recall = tp / (tp + fn) if (tp + fn) else 0.0
	f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

	metrics = PopeMetrics(
		total_questions=total_questions,
		answered=answered,
		evaluated=evaluated,
		tp=tp,
		fp=fp,
		tn=tn,
		fn=fn,
		accuracy=accuracy,
		precision=precision,
		recall=recall,
		f1=f1,
	)

	diagnostics = {
		"duplicate_questions": duplicate_questions,
		"duplicate_answers": duplicate_answers,
		"invalid_question_rows": invalid_question_rows,
		"invalid_answer_rows": invalid_answer_rows,
		"extra_answer_ids": len(set(qid_to_pred) - set(qid_to_label)),
		"missing_answer_ids": len(set(qid_to_label) - set(qid_to_pred)),
	}
	return metrics, diagnostics


def _parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Compute POPE Accuracy/Precision/Recall/F1 from JSONL files")
	parser.add_argument(
		"--question-file",
		type=Path,
		required=True,
		help="POPE questions JSONL (must contain question_id and label=yes/no)",
	)
	parser.add_argument(
		"--answers-file",
		type=Path,
		required=True,
		help="Model answers JSONL (must contain question_id and text=Yes/No)",
	)
	parser.add_argument(
		"--save-json",
		type=Path,
		default=None,
		help="Optional path to save computed metrics as JSON",
	)
	return parser.parse_args()


def main() -> None:
	args = _parse_args()
	metrics, diagnostics = compute_pope_metrics(args.question_file, args.answers_file)

	coverage = (metrics.evaluated / metrics.total_questions) if metrics.total_questions else 0.0

	print("==== POPE Results ====")
	print(f"Question file : {args.question_file}")
	print(f"Answers file  : {args.answers_file}")
	print(f"Coverage      : {metrics.evaluated}/{metrics.total_questions} ({coverage:.2%})")
	print(f"TP/FP/TN/FN   : {metrics.tp}/{metrics.fp}/{metrics.tn}/{metrics.fn}")
	print(f"Accuracy      : {metrics.accuracy:.4f}")
	print(f"Precision     : {metrics.precision:.4f}")
	print(f"Recall        : {metrics.recall:.4f}")
	print(f"F1            : {metrics.f1:.4f}")
	if any(v != 0 for v in diagnostics.values()):
		print("---- Diagnostics ----")
		for k, v in diagnostics.items():
			if v:
				print(f"{k}: {v}")

	if args.save_json is not None:
		payload = {"metrics": asdict(metrics), "diagnostics": diagnostics}
		args.save_json.parent.mkdir(parents=True, exist_ok=True)
		args.save_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
		print(f"Saved JSON to : {args.save_json}")


if __name__ == "__main__":
	main()
