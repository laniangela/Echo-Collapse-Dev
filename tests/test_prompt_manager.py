from echo_collapse.prompt_manager import BASE_REPLAY_MAX_MESSAGES, build_messages


def test_build_messages_keeps_older_intervention_turns_in_base_replay():
    msgs = build_messages(
        [
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1", "meta": {"intervention": "FRICTION"}},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": "a2", "meta": {"intervention": "NONE"}},
            {"role": "user", "content": "u3"},
            {"role": "assistant", "content": "a3", "meta": {"intervention": "RESOLVE"}},
        ],
        "u4",
    )

    assert msgs == [
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": "a2"},
        {"role": "user", "content": "u3"},
        {"role": "assistant", "content": "a3"},
        {"role": "user", "content": "u4"},
    ]


def test_prompt_replay_caps_expand_to_thirty_turns():
    memory_turns = []
    for idx in range(40):
        memory_turns.append({"role": "user", "content": f"u{idx}"})
        memory_turns.append({"role": "assistant", "content": f"a{idx}", "meta": {"intervention": "NONE"}})

    base_msgs = build_messages(memory_turns, "latest")

    assert len(base_msgs) == BASE_REPLAY_MAX_MESSAGES
