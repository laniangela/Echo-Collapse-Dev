from echo_collapse.controller import ECController


class FakeModel:
    def chat(self, system, messages, **kwargs):
        user = messages[-1]["content"] if messages else ""
        return f"reply:{user}"

    def embed(self, texts):
        vecs = []
        for t in texts:
            s = str(t or "")
            vecs.append(
                [
                    float(len(s) % 17 + 1),
                    float(sum(ord(c) for c in s) % 101 + 1),
                    float((s.count("i") + s.count("o") + 1)),
                ]
            )
        return vecs


def test_three_turn_loop_populates_prev_similarity_signals(monkeypatch, turn_context):
    monkeypatch.setattr("echo_collapse.controller.get_model", lambda: FakeModel())

    ec = ECController()
    start = "how do I fix a radio that hums"
    follow_up = "still humming after I replaced one capacitor"
    first = ec.evaluate(turn_context(start))
    second = ec.evaluate(turn_context(follow_up, (start, first)))
    third = ec.evaluate(turn_context(
        "it still hums after I changed another part", (start, first), (follow_up, second)
    ))

    assert first.signals["prompt_similarity_prev1"] is None
    assert first.signals["prompt_similarity_mean_prev2"] is None
    assert second.signals["prompt_similarity_prev1"] is not None
    assert second.signals["prompt_similarity_prev2"] is None
    assert second.signals["prompt_similarity_mean_prev2"] == second.signals["prompt_similarity_prev1"]
    assert third.signals["prompt_similarity_prev1"] is not None
    assert third.signals["prompt_similarity_prev2"] is not None
    assert third.signals["prompt_similarity_mean_prev2"] is not None
    assert second.signals["original_reply_similarity_prev1"] is not None
    assert third.signals["prompt_similarity_mean_prev2"] == (
        third.signals["prompt_similarity_prev1"] + third.signals["prompt_similarity_prev2"]
    ) / 2.0
    assert third.original_reply == third.final_reply
    assert third.profile["inputs"]["original_reply_similarity_prev2"] is not None
