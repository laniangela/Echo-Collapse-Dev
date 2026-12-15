from ui_ec_console import app as console_app


def test_gateway_system_prompt_ignores_upstream_system_text():
    prompt = console_app._compose_gateway_system_prompt(
        "SECRET VAPI PROMPT: always mention appointment policy."
    )

    assert "SECRET VAPI PROMPT" not in prompt
    assert "appointment policy" not in prompt
    assert "You are Alethe" in prompt
    assert "Gateway response guidance" in prompt
