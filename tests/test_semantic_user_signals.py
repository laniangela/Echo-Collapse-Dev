from echo_collapse.semantic_user_signals import SemanticUserSignals


def test_settled_state_ignored_score_rises_when_reply_moves_back_toward_prior_move():
    signals = SemanticUserSignals(lambda texts: [[0.0, 0.0] for _ in texts])
    signals._scope_vectors = [[0.0, 0.0]]
    signals._unresolved_vectors = [[0.0, 0.0]]
    signals._task_misalignment_vectors = [[0.0, 0.0]]
    signals._recap_vectors = [[0.0, 0.0]]
    signals._settled_state_vectors = [[0.0, 1.0]]

    score = signals.settled_state_ignored_score(
        current_reply_embed=[1.0, 0.0],
        recent_user_embeds=[[0.0, 1.0]],
        recent_reply_embeds=[[1.0, 0.0]],
    )

    assert score > 0.9


def test_task_misalignment_feedback_score_uses_dedicated_repair_prototypes():
    signals = SemanticUserSignals(lambda texts: [[1.0, 0.0] for _ in texts])

    assert signals.task_misalignment_feedback_score([1.0, 0.0]) == 1.0
    assert signals.task_misalignment_feedback_score([0.0, 1.0]) == 0.0


def test_warmup_embeds_only_the_five_observed_user_signal_groups_once():
    from echo_collapse import semantic_user_signals as user

    batches = []

    def embed(texts):
        batches.append(texts)
        return [[1.0, 0.0] for _ in texts]

    signals = SemanticUserSignals(embed)
    signals.ensure_vectors()
    signals.ensure_vectors()
    assert batches == [
        user._SCOPE_CORRECTION_PROTOTYPES,
        user._UNRESOLVED_NEED_PROTOTYPES,
        user._TASK_MISALIGNMENT_FEEDBACK_PROTOTYPES,
        user._RECAP_RESTATE_PROTOTYPES,
        user._SETTLED_STATE_PROTOTYPES,
    ]
