"""HTTP-free integration coverage for the narrative experiment and replay."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from src.agent.services.narrative_events import event_prompt
from tools.agent_eval.generator_replay import MODEL
from tools.agent_eval.narrative_audit import replay_stage
from tools.agent_eval.narrative_metrics import score
from tools.agent_eval.narrative_p0 import ARMS, Trial, freeze, read


def test_trial_end_to_end_and_restart(tmp_path: Path) -> None:
    case = "synthetic"
    question = "Что случилось с запиской?"
    book = {7: "Лея нашла записку.\n\nОна передала её Дану."}
    summaries = {7: "Лея передала записку."}
    hints = {7: "[person-123] Лея — нашла и отдала записку."}
    freeze(tmp_path / f"frozen/{case}.json", dict(
        book=book, question=question, hints=hints, summaries=summaries,
    ))
    for arm, cards in (("events", hints), ("events_text", None)):
        prompt = event_prompt(question, book, summaries, cards)
        freeze(tmp_path / f"inputs/{arm}/{case}.json", dict(id=case, **prompt))
    for arm in ("A", "B", "H1"):
        freeze(tmp_path / f"inputs/{arm}/{case}.json", dict(
            id=case, user=question + "\n" + book[7], system="Ответь по тексту.",
        ))

    requests: list[dict[str, Any]] = []
    answer_text = "Записка оказалась у Дана."

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        system, user = (msg["content"] for msg in body["messages"])
        if len(requests) == 1:
            raw = "  {broken response\r\n"
        else:
            if '"events":' in system:
                person = "C1" if "[C1]" in user else None
                result = {"events": [
                    dict(block=7, kind="action", description=action,
                         roles=[dict(person="Лея", role="действует", entity_id=person)],
                         paragraphs=[i])
                    for i, action in enumerate(("Нашла", "Передала"), 1)
                ]}
            elif '"links":' in system:
                result = {"links": [dict(
                    source="E1", target="E2", type="before",
                    reason="Находка предшествует передаче.",
                )]}
            else:
                result = dict(final_answer=answer_text, has_evidence=True)
            raw = json.dumps(result, ensure_ascii=False)
        return httpx.Response(200, json=dict(
            choices=[dict(message=dict(content=raw), finish_reason="stop")],
            model=MODEL, usage=dict(prompt_tokens=10, completion_tokens=5),
        ))

    def run(trial: Trial) -> None:
        for stage in ("events", "events_text"):
            trial.extract(stage, case)
        for arm in ARMS:
            trial.answer(arm, case, 1)

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        trial = Trial(tmp_path, client, 1)
        run(trial)
        for stage in ("events", "events_text", "links"):
            record = read(tmp_path / f"parsed/{stage}/{case}.json")
            replay_stage(tmp_path, case, stage, record)
            record[stage if stage == "links" else "events"].clear()
            with pytest.raises(ValueError, match="Inconsistent"):
                replay_stage(tmp_path, case, stage, record)
        count = len(requests)
        assert count == len(ARMS) + 4
        budget = trial.budget.totals()
        assert budget["pending_usd"] == 0
        inputs = tmp_path / "inputs"
        parsed = tmp_path / "parsed"
        events = read(parsed / f"events/{case}.json")
        base = read(inputs / f"A/{case}.json")["user"]
        c_prompt = read(inputs / f"C/{case}.json")["user"]
        d_prompt = read(inputs / f"D/{case}.json")["user"]
        assert c_prompt.startswith(base)
        assert d_prompt.startswith(c_prompt)
        assert "Находка предшествует" in d_prompt[len(c_prompt):]
        assert "person-123" in c_prompt
        assert "person-123" not in read(inputs / f"C_text/{case}.json")["user"]
        assert answer_text in read(inputs / f"Revision_1/{case}.json")["user"]
        assert events["attempts"] == ["events_v2_1", "events_v2_2"]
        assert events["events"][0]["roles"][0]["entity_id"] == "person-123"
        for event in events["events"]:
            for span in event["evidence"]:
                assert book[7][span["start"]:span["end"]] == span["quote"]
        calls = tmp_path / "calls"
        assert (calls / f"events_v2_1/{case}/raw.txt").read_bytes() == (
            b"  {broken response\r\n"
        )
        for target in calls.glob(f"*/{case}"):
            original = read(target / "response.json")["choices"][0]["message"]
            raw_bytes = (target / "raw.txt").read_bytes()
            assert raw_bytes == original["content"].encode("utf-8")
        for arm in ARMS:
            saved = read(tmp_path / f"answers/{arm}_1/{case}.json")
            assert saved["answer"] == answer_text
            assert saved["status"] == "ok"

        restarted = Trial(tmp_path, client, 1)
        run(restarted)
        assert restarted.budget.totals() == budget
        assert len(requests) == count
        tampered = read(inputs / f"A/{case}.json")
        tampered["user"] += " Подмена"
        with pytest.raises(ValueError, match="Changed request"):
            restarted.invoke("A_1", tampered, json.loads)
        assert len(requests) == count


def test_score_requires_transitions_and_valid_evidence(tmp_path: Path) -> None:
    ref = dict(required=["Действие"], narrative=dict(
        events={"act": dict(status="required"), "result": dict(status="required")},
        directed_links=[dict(status="optional"),
                        dict(status="required", source="act", target="result")],
    ))
    grade = dict(hit=[0], miss_events=[], miss_links=[1], reason="Нет перехода",
                 critical=False, verified=False)
    metrics = score(grade, ref, tmp_path)
    assert metrics["complete"] and not metrics["full"]
    assert metrics["events"] == 2 and metrics["links"] == 0
    partial = score(dict(grade, miss_links=[], miss_events=["result"]), ref, tmp_path)
    assert partial["links"] == 1 and partial["links_with_both_events"] == 0
    with pytest.raises(ValueError):
        score(dict(grade, verified=True), ref, tmp_path)
    with pytest.raises(ValueError):
        score(dict(grade, miss_links=[0]), ref, tmp_path)
    assert not score(dict(grade, critical=True), ref, tmp_path)["complete"]
    assert score(dict(grade, miss_links=[]), ref, tmp_path)["full"]
