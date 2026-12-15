from echo_collapse.turn_engine import SEMANTIC_HISTORY_MAX, sampled_recent_embeds
from echo_collapse import ECController


def test_turn_timings(turn_context):
    turn = ECController().evaluate(turn_context("First prompt"))
    for key in ("turn_wall_ms", "draft_model_ms", "draft_embed_ms", "compute_signals_ms"):
        assert 0 <= turn.timings[key] <= turn.timings["turn_wall_ms"]


def test_semantic_history_max_is_seven():
    assert SEMANTIC_HISTORY_MAX == 7


def test_sampled_recent_embeds_uses_1_2_4_7_steps():
    history = ["u1", "u2", "u3", "u4", "u5", "u6", "u7"]

    assert sampled_recent_embeds(history) == ["u7", "u6", "u4", "u1"]
