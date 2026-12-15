from echo_collapse.model_client import ModelClient


def test_local_chat_uses_supplied_context():
    model = ModelClient(api_key="")
    system = "rewrite prompt without brittle purpose markers"
    messages = [
        {
            "role": "user",
            "content": (
                "Context:\n\n"
                "Document D1: Router guide\n"
                "Restart the router and wait 30 seconds.\n\n"
                "User question: How should I fix the router?"
            ),
        },
    ]

    reply = model.chat(system, messages, label="rewrite_test")

    assert "Restart the router" in reply
    assert "[D1]" in reply
