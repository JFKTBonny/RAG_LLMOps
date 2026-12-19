import pytest

from rag_project.prompts import NO_ANSWER, load_prompt, render


def test_ask_returns_grounded_answer_with_sources(pipeline, fake_llm):
    answer = pipeline.ask("How many vacation days do employees get?")
    assert answer.answered
    assert answer.sources and answer.sources[0].metadata["source"] == "handbook.txt"
    assert "20 days of paid vacation" in fake_llm.prompts[0]  # context reached the prompt
    assert {"retrieve", "rerank", "generate", "total"} <= set(answer.timings_ms)
    assert answer.usage["prompt_tokens"] > 0


def test_ask_declines_without_calling_llm_when_nothing_relevant(pipeline, fake_llm):
    answer = pipeline.ask("Quantum chromodynamics lattice?")
    assert not answer.answered
    assert answer.answer == NO_ANSWER
    assert fake_llm.prompts == []


def test_llm_refusal_is_reported_as_not_answered(pipeline, fake_llm):
    fake_llm.reply = NO_ANSWER
    assert not pipeline.ask("How many vacation days?").answered


@pytest.mark.parametrize("question", ["", "   ", "x" * 5000])
def test_invalid_questions_are_rejected(pipeline, question):
    with pytest.raises(ValueError):
        pipeline.ask(question)


def test_faithfulness_judge_parses_score(pipeline, fake_llm):
    answer = pipeline.ask("How many vacation days?")
    fake_llm.reply = "Score: 0.9"
    assert pipeline.judge_faithfulness(answer) == 0.9
    fake_llm.reply = "not a number"
    assert pipeline.judge_faithfulness(answer) is None


def test_prompts_render_and_unknown_version_fails():
    text = render("answer", "v1", context="CTX", question="Q?")
    assert "CTX" in text and "Q?" in text and NO_ANSWER in text
    with pytest.raises(FileNotFoundError):
        load_prompt("answer", "v999")


def test_health(pipeline):
    health = pipeline.health()
    assert health["status"] == "ok"
    assert health["index"]["chunks"] > 0
