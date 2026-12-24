from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import openpyxl
from pydantic import BaseModel, Field



class CheckEval(BaseModel):
    check_id: str
    passed: int = Field(ge=0, le=1, strict=True)
    reason: str = ""


class EvalResponse(BaseModel):
    checks: list[CheckEval]
    overall_comment: str = ""


@dataclass
class QuestionRow:
    question_id: int
    question: str
    reference_answer: str


@dataclass
class CheckRow:
    question_id: int
    check_id: str
    binary_check: str
    expected: int
    weight: float


def _load_xlsx(path: Path) -> tuple[list[QuestionRow], dict[int, list[CheckRow]]]:
    wb = openpyxl.load_workbook(path)
    if not {"Questions", "BinaryChecks"}.issubset(wb.sheetnames):
        raise ValueError("Binary evaluation requires Questions and BinaryChecks sheets")
    qws = wb["Questions"]
    cws = wb["BinaryChecks"]

    questions: list[QuestionRow] = []
    for row in qws.iter_rows(min_row=2, values_only=True):
        if not row or row[0] is None:
            continue
        questions.append(
            QuestionRow(
                question_id=int(row[0]),
                question=str(row[1] or ""),
                reference_answer=str(row[2] or ""),
            )
        )

    checks_by_q: dict[int, list[CheckRow]] = {}
    for row in cws.iter_rows(min_row=2, values_only=True):
        if not row or row[0] is None:
            continue
        item = CheckRow(
            question_id=int(row[0]),
            check_id=str(row[1]),
            binary_check=str(row[2] or ""),
            expected=int(row[3] if row[3] is not None else 1),
            weight=float(row[4] if row[4] is not None else 1.0),
        )
        checks_by_q.setdefault(item.question_id, []).append(item)

    ids = {q.question_id for q in questions}
    if not ids or len(ids) != len(questions) or ids != set(checks_by_q):
        raise ValueError("Questions must be unique and have matching checks")
    for checks in checks_by_q.values():
        if len({c.check_id for c in checks}) != len(checks):
            raise ValueError("Duplicate check ID within question")
        if any(c.expected not in (0, 1) or c.weight < 0 for c in checks):
            raise ValueError("Invalid binary check or negative weight")
    return questions, checks_by_q


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("Duplicate key in JSON")
    return values


def _load_answers_json(path: Path) -> dict[int, str]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_pairs)
    if isinstance(payload, dict):
        payload = [{"question_id": k, "answer": v} for k, v in payload.items()]
    if not isinstance(payload, list):
        raise ValueError("Expected answers keyed by question_id")
    answers: dict[int, str] = {}
    for item in payload:
        if not isinstance(item, dict) or "question_id" not in item:
            raise ValueError("Expected question_id, cannot infer IDs from XLSX row numbers")
        if not str(item["question_id"]).isdecimal():
            raise ValueError("Expected integer question_id")
        qid = int(item["question_id"])
        value = item.get("answer", item.get("candidate_answer"))
        if qid in answers or not isinstance(value, str):
            raise ValueError(f"Duplicate ID or invalid answer for {qid}")
        answers[qid] = value
    return answers


def _normalize(s: str) -> str:
    return " ".join((s or "").split()).strip().lower()


def _evaluate(
    *,
    questions: list[QuestionRow],
    checks_by_q: dict[int, list[CheckRow]],
    answers_by_q: dict[int, str],
    self_check: bool = False,
    verdicts: dict[int, EvalResponse] | None = None,
) -> dict[str, Any]:
    if self_check and (answers_by_q or verdicts):
        raise ValueError("Reference self-check must be run separately")
    expected_ids = {q.question_id for q in questions}
    if len(expected_ids) != len(questions):
        raise ValueError("Duplicate question ID")
    extra = (answers_by_q.keys() | (verdicts or {}).keys()) - expected_ids
    if extra:
        raise ValueError(f"Unknown question IDs: {sorted(extra)}")
    per_question = []
    total_expected = 0.0
    total_passed = 0.0

    for q in questions:
        checks = checks_by_q.get(q.question_id, [])
        candidate = q.reference_answer if self_check else answers_by_q.get(q.question_id, "")
        answered = bool(candidate.strip())
        exact = answered and _normalize(candidate) == _normalize(q.reference_answer)

        got: dict[str, CheckEval] = {}
        llm_comment = "skipped_llm"

        llm_eval = (verdicts or {}).get(q.question_id) if answered else None
        if llm_eval is not None:
            got = {c.check_id: c for c in llm_eval.checks}
            if len(got) != len(llm_eval.checks) or got.keys() - {c.check_id for c in checks}:
                raise ValueError(f"Duplicate or unknown verdict for {q.question_id}")
            llm_comment = llm_eval.overall_comment

        check_rows = []
        expected_sum = 0.0
        passed_sum = 0.0

        for c in checks:
            expected_sum += c.weight
            total_expected += c.weight

            if self_check and exact:
                passed = c.expected
                reason = "exact_match_with_reference"
            else:
                item = got.get(c.check_id)
                passed = item.passed if item is not None else None
                reason = item.reason if item else ("unreviewed" if answered else "missing_answer")

            score = c.weight if (passed == c.expected) else 0.0
            passed_sum += score
            total_passed += score

            check_rows.append(
                {
                    "check_id": c.check_id,
                    "expected": c.expected,
                    "passed": passed,
                    "weight": c.weight,
                    "score": score,
                    "binary_check": c.binary_check,
                    "reason": reason,
                }
            )

        per_question.append(
            {
                "question_id": q.question_id,
                "question": q.question,
                "exact_reference_match": exact,
                "answered": answered,
                "evaluated": answered and bool(check_rows) and all(
                    row["passed"] is not None for row in check_rows
                ),
                "score": passed_sum,
                "max_score": expected_sum,
                "percent": round((passed_sum / expected_sum * 100.0), 2) if expected_sum else 0.0,
                "overall_comment": llm_comment,
                "checks": check_rows,
            }
        )

    reviewed = [row for row in per_question if row["evaluated"]]
    correct = sum(
        all(c["passed"] == c["expected"] for c in row["checks"])
        for row in reviewed
    )
    reviewed_weight = sum(row["max_score"] for row in reviewed)
    overall = round(total_passed / total_expected * 100, 2) if total_expected else None
    return {
        "self_check": self_check,
        "expected_questions": len(questions),
        "correct_questions": correct,
        "correct_question_percent": round(correct * 100 / len(questions), 2) if questions else None,
        "correct_reviewed_percent": round(correct * 100 / len(reviewed), 2) if reviewed else None,
        "answered_questions": sum(row["answered"] for row in per_question),
        "evaluated_questions": len(reviewed),
        "missing_answers": [row["question_id"] for row in per_question if not row["answered"]],
        "reviewed_percent": (
            round(sum(row["score"] for row in reviewed) / reviewed_weight * 100, 2)
            if reviewed_weight else None
        ),
        "overall_percent": overall,
        "overall_score": total_passed,
        "overall_max_score": total_expected,
        "questions": per_question,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Binary evaluator for ReAct agent answers")
    parser.add_argument(
        "--questions-xlsx",
        default="scenatio_helper/test_data/test_questions_binary_eval_v3.xlsx",
    )
    parser.add_argument("--output-dir", default="scenatio_helper/test_data/results")
    parser.add_argument("--run-name", default="agent_eval")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--self-check", action="store_true", help="Check reference data only")
    mode.add_argument("--codex-verdicts", type=Path, help="JSON question IDs to EvalResponse")
    parser.add_argument(
        "--answers-json",
        default="",
        help="Optional path to candidate answers: dict {question_id: answer} or list of {question_id, answer}",
    )
    args = parser.parse_args()

    questions_xlsx = Path(args.questions_xlsx)
    output_root = Path(args.output_dir)
    run_id = f"{args.run_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    questions, checks_by_q = _load_xlsx(questions_xlsx)
    answers_by_q = _load_answers_json(Path(args.answers_json)) if args.answers_json else {}

    verdicts = {}
    if args.codex_verdicts:
        payload = json.loads(
            args.codex_verdicts.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_pairs
        )
        if not isinstance(payload, dict) or not all(k.isdecimal() for k in payload):
            raise ValueError("Expected verdicts keyed by question ID")
        for key, value in payload.items():
            if int(key) in verdicts:
                raise ValueError(f"Duplicate question ID {key}")
            verdicts[int(key)] = EvalResponse.model_validate(value)
    report = _evaluate(
        questions=questions,
        checks_by_q=checks_by_q,
        answers_by_q=answers_by_q,
        self_check=args.self_check,
        verdicts=verdicts,
    )

    (run_dir / "evaluation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    summary = {
        "run_id": run_id,
        "questions_xlsx": str(questions_xlsx),
        "self_check": args.self_check,
        "answered_questions": report["answered_questions"],
        "evaluated_questions": report["evaluated_questions"],
        "expected_questions": report["expected_questions"],
        "correct_questions": report["correct_questions"],
        "correct_question_percent": report["correct_question_percent"],
        "correct_reviewed_percent": report["correct_reviewed_percent"],
        "reviewed_percent": report["reviewed_percent"],
        "answers_json": args.answers_json,
        "overall_percent": report["overall_percent"],
        "overall_score": report["overall_score"],
        "overall_max_score": report["overall_max_score"],
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
