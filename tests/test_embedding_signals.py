import asyncio
import json

import pytest

from echo_collapse import ECController
from echo_collapse.metrics import compute_signals, paper_signal_view, public_signal_view


def test_cross_turn_operands_and_delivered_replies():
    from echo_collapse.metrics import embedding_signal_view

    signals = compute_signals(
        "current", "draft", [0, 1], [1, 0],
        prev_user_embeds=[[1, 0], [0, 1]],
        prev_reply_embeds=[[1, 0], [0, 1]],
        prev_final_reply_embeds=[[0, 1], [-1, 0]],
    )
    extra = embedding_signal_view(signals)
    assert len(extra) == 9
    assert not extra.keys() & (paper_signal_view(signals).keys() | public_signal_view(signals).keys())
    assert extra["original_reply_continuity_with_prompt_prev1"] == 1
    assert extra["original_reply_continuity_with_prompt_prev2"] == 0
    assert extra["prompt_recurrence_between_prev1_prev2"] == 0
    assert extra["final_reply_recurrence_between_prev1_prev2"] == 0
    assert extra["prompt_prev1_final_reply_prev1_continuity"] == 0
    assert extra["prompt_prev2_final_reply_prev2_continuity"] == 0
    assert signals["original_reply_similarity_prev1"] == 1


def test_missing_final_is_not_replaced_with_draft():
    signals = compute_signals(
        "current", "draft", [0, 1], [1, 0], prev_user_embeds=[[1, 0], [0, 1]],
        prev_reply_embeds=[[1, 0], [0, 1]], prev_final_reply_embeds=[None, [0, 1]],
    )
    assert signals["final_reply_recurrence_between_prev1_prev2"] is None
    assert signals["prompt_prev1_final_reply_prev1_continuity"] is None
    assert signals["prompt_prev2_final_reply_prev2_continuity"] == 1


def test_region_blocks_share_the_draft_embedding_call(monkeypatch):
    engine = ECController()
    calls = []
    blocks = [f"Here is {word}" for word in "one two three four five six seven eight".split()]
    vectors = {"Here is one\nHere is two": [1, 0],
               "Here is four\nHere is five": [3, 4],
               "Here is seven\nHere is eight": [-1, 0]}

    def embed(texts):
        calls.append(texts)
        return [vectors.get(t, [1, 0]) for t in texts]

    monkeypatch.setattr(engine.model, "embed", embed)
    out = engine.controller("Describe this sequence", draft=". ".join(blocks))
    assert any(set(vectors) <= set(batch) and "Describe this sequence" in batch for batch in calls)
    assert len(out["signals"]) == 25
    extra = out["embedding_signals"]
    assert extra["prompt_original_reply_opening_continuity"] == 1
    assert extra["prompt_original_reply_middle_continuity"] == pytest.approx(.6)
    assert extra["prompt_original_reply_ending_continuity"] == 0
    assert all(value is None for key, value in extra.items() if "prev" in key)


def test_console_history_review_and_reset():
    from ui_ec_console import app

    session = app.Session()
    turns = [asyncio.run(session.one_turn(q))[1] for q in (
        "Describe the first item", "Describe the second item", "Compare the two items"
    )]
    a, b, c = [turn["signals"] for turn in turns]
    extra = app._console_diagnostics_view(turns[-1])["embedding_signals"]
    assert extra["prompt_recurrence_between_prev1_prev2"] == b["prompt_similarity_prev1"]
    assert extra["final_reply_recurrence_between_prev1_prev2"] == b["original_reply_similarity_prev1"]
    assert extra["prompt_prev1_final_reply_prev1_continuity"] == b["cosine_user_reply"]
    assert extra["prompt_prev2_final_reply_prev2_continuity"] == a["cosine_user_reply"]
    assert c["prompt_original_reply_middle_continuity"] is None
    assert c["prompt_original_reply_ending_continuity"] is None
    records = [json.loads(line) for line in app.ANNOTATIONS_PATH.read_text().splitlines()]
    assert records[-1]["embedding_signals"] == extra
    assert json.loads(app.review_card(records[-1]["id"]).body)["embedding_signals"] == extra
    session.reset_conversation()
    assert not session.prev_final_reply_embeds


@pytest.mark.parametrize("delivered", [None, [0, 1]])
def test_rewritten_history_keeps_the_delivered_slot(delivered):
    from ui_ec_console.app import Session
    from echo_collapse.turn_engine import update_similarity_state

    session = Session()
    update_similarity_state(
        state=session, emb_user=[1, 0], emb_reply=[1, 0], emb_final_reply=delivered,
        original_reply="original", final_reply="edited",
    )
    assert list(session.prev_final_reply_embeds) == [delivered]
    assert list(session.prev_original_reply_embeds) == [[1, 0]]
    assert session._recent_reply_embeds_for_recurrence()[0] == [1, 0]


def test_gateway_delivered_replies_are_available_for_both_previous_turns():
    from ui_ec_console.app import Session
    from echo_collapse.openai_compat.router import ChatMessage, _seed_session_from_messages

    session = Session()
    messages = [ChatMessage(role=role, content=text) for role, text in [
        ("user", "first question"), ("assistant", "first response"),
        ("user", "next question"), ("assistant", "second response"), ("user", "last question"),
    ]]
    _seed_session_from_messages(session, messages)
    _, result = asyncio.run(session.one_turn("last question", source="gateway"))
    assert result["signals"]["prompt_prev2_final_reply_prev2_continuity"] == session.history[0]["signals"]["cosine_user_reply"]
    assert result["signals"]["prompt_prev1_final_reply_prev1_continuity"] == session.history[1]["signals"]["cosine_user_reply"]
