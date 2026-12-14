# Echo Collapse Dev

Development baseline for the Echo Collapse console and routing engine, sourced
from the September 17, 2026 pre-DX snapshot (`598f21e`).

## Run the console

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
./start_service.sh
```

Open `http://127.0.0.1:8000/`. Set `OPENAI_API_KEY` before starting the console
to use OpenAI. Without a key, the console uses its local fallback.
