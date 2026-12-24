"""P0.2. Check the actual answer parser and the message handed to the chain."""
import os
from typing import Any
from unittest.mock import patch

import pytest
from pydantic import ValidationError

with patch.dict(os.environ, {
    "OPENAI_API_KEY": "offline-test", "DEEPSEEK_API_KEY": "offline-test",
    "FORCE_RELOAD": "False", "USE_FAISS": "False",
}):
    from src.agent.prompts.final_answer_prompt import (
        answer_agent, answer_parser, final_answer_prompt_with_format,
    )
    from src.agent.prompts.output_models import FinalAnswerOutput


def test_single_word_and_explicit_abstention() -> None:
    result = answer_parser.invoke('{"has_evidence":true,"final_answer":" Маяк "}')
    assert result.has_evidence and result.final_answer == "Маяк"
    assert not FinalAnswerOutput(
        final_answer="Нет сведений", has_evidence=False,
    ).has_evidence
    assert "minLength\": 50" not in final_answer_prompt_with_format


@pytest.mark.parametrize("data", [
    {"final_answer": "Без флага"},
    {"final_answer": "Кто-то", "has_evidence": "false"},
    {"final_answer": "Кто-то", "has_evidence": 1},
    {"final_answer": "  \n", "has_evidence": False},
])
def test_bad_structure(data: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        FinalAnswerOutput.model_validate(data)


def test_separate_prose_and_graph_in_one_search() -> None:
    question = "Кто произнёс эти слова?"
    message = answer_agent.make_user_prompt(
        question, [], [
            {"semantic_search": "[semantic_search:nodes_texts]\nГраф\n"
                                "[semantic_search:quote_texts]\nСцена"},
            {"deterministic_graph_expand": "Пересказ\n"
                                           "[deterministic_graph_expand:chapters_text]\nРечь"},
        ],
    )["messages"][0][1]
    assert question in message and "Размышления" not in message
    assert message.count("ОТРЫВКИ КНИГИ") == 2
    assert message.count("ПОДСКАЗКИ ГРАФА") == 2
    assert all(v in message for v in ("Граф", "Сцена", "Пересказ", "Речь"))


@pytest.mark.parametrize("text", [
    '{"has_evidence":true,"final_answer":"Оборвано',
    '{"has_evidence":true,"final_answer":"Ответ"} хвост',
    '{"has_evidence":false,"has_evidence":true,"final_answer":"Ответ"}',
    '```json\n{"has_evidence":true,"final_answer":"Ответ"}',
])
def test_parser_never_completes_broken_json(text: str) -> None:
    with pytest.raises(ValueError):
        answer_parser.invoke(text)


def test_complete_markdown_fence() -> None:
    text = '```json\n{"has_evidence":true,"final_answer":"Ответ"}\n```'
    assert answer_parser.invoke(text).final_answer == "Ответ"
