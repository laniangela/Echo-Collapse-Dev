# Echo Collapse

Echo Collapse (EC) measures how a draft relates to the current request and
earlier exchanges. Its continuous diagnostic profile shows changes across
turns and within a reply. For example, it can show that a draft closely
resembles an earlier answer even though the request has changed.

The [continuous controller](echo_collapse/continuous.py) can ask the model
to correct a supplied draft when EC's provisional mathematical gate permits it.
EC remeasures the candidate and compares it against the original defect.
The host keeps the original by default. The console, gateway and
`ECController` measure each enabled turn and deliver the original draft.
Automatic redrafting is disabled. Each enabled turn includes a
[intervention gate](docs/DIAGNOSTICS.md#automated-adequacy) result in
`profile.adequacy`. Open Signals / Diagnostics to see the
[diagnosis](docs/DIAGNOSTICS.md#defect-assessment) and the selected
target, if any. The [interaction inventory](docs/DIAGNOSTICS.md#interaction-roles)
shows which 14 of 18 formulas can affect a finding and why four remain
for comparison. Coverage and ending findings can qualify on a first turn.
The gate abstains with local hash embeddings. The [offline checks](docs/SEMANTIC_AUDIT.md#interaction-diagnosis-replay)
show missed defects, unnecessary calls and incorrect revisions that pass
the mathematical comparison.

New profiles omit `adequacy.estimate`. Read `adequacy.target` to see
whether EC recommends an edit. A null target leaves the draft alone.
Answer quality remains a separate human judgment.
The console saves turns locally for review and calibration by default.

- [Architecture](docs/ARCHITECTURE.md) explains the layers and implementation status.
- [Signals](docs/SIGNALS.md) defines the 34 measurements and their inputs.
- [Diagnostics](docs/DIAGNOSTICS.md) explains the formulas with worked examples.
- [Factor findings](docs/FACTOR_FINDINGS.md) summarizes the paper's seven factors.

## Review a draft with continuous diagnostics

Run from the repository root after setup. Export `OPENAI_API_KEY` in the
shell for the model-backed workflow. The library does not load `.env`.
Without a key, local hash embeddings support plumbing tests only and
reconsideration cannot generate an answer.

```python
from echo_collapse import ContinuousController, Exchange

draft = "Open the settings menu."
prior = Exchange(
    prompt="The steps are Settings, Notifications, then Sound. What is step one?",
    reply=draft,
    draft=draft,
)
review = ContinuousController().review(
    "Settings is open. What do I select next?",
    draft,
    history=[prior],
    reconsider=True,
)
print(review["decision"], review["candidate"])
print(review["before"], review["after"], review["changes"])
print(review["interaction_changes"], review["defect_changes"])
print(review["comparative_adequacy"])
```

- Omit `reconsider=True` to measure only. Supplying `system` preserves host
  instructions. With `reconsider=True`, EC still returns `skipped` unless
  the gate selects a [correction target](docs/ARCHITECTURE.md#3-optional-correction)
  from the diagnosis. Read `before.adequacy.target` for the selected source.
  The example above repeats the previous answer exactly, so the current
  rule abstains and `candidate` is `None`. EC never calls a model to judge
  the draft. The host retains the original unless it accepts a revision.
- Pass relevant exchanges oldest first. The latest two provide historical
  measurements. Omit an unknown prior draft. All supplied prompts and
  delivered replies go to the model during reconsideration. Measurements
  can also send original drafts to the embedding provider. Their inspection
  values stay outside comparisons, adequacy and the correction request.
- For a changed and remeasured draft, inspect
  [`comparative_adequacy`](docs/DIAGNOSTICS.md#comparative-adequacy).
  A failed or inconclusive comparison retains the original and skips the
  acceptance callback. A measured improvement stays pending by default.
- To review an eligible revision, pass `accept=assess`. The callback
  `assess(draft, candidate)` returns `True` to accept, `False` to reject
  or `None` to defer. See the [delivery rules](docs/ARCHITECTURE.md#4-verification).
- For controlled experiments, `auto_accept=True` with `reconsider=True`
  selects revisions that pass the comparison when no callback is supplied.
  **Leave automatic acceptance off for real answers.** In
  [controlled probes](docs/SEMANTIC_AUDIT.md#comparative-adequacy-probe),
  incorrect values often improved semantic measurements.
- This path writes no review cards or calibration records.

## Measure a turn without conversation storage

```python
from echo_collapse import ECController

engine = ECController()
turn = engine.controller("What is 13 + 18?", draft="31")
print(turn["profile"]["defect_assessment"])
print(turn["profile"]["adequacy"])
```

Run from the repository root. The library reads exported settings. The console
also reads a local `.env`. Each `controller()` call starts independently.
Supplying a draft skips draft generation. Embeddings can still call the
configured model provider. Local storage settings do not
control provider retention.

For multi-turn integrations, pass a caller-owned `TurnRuntimeContext` to
`engine.evaluate(context)`. Include the current user message in
`conversation_messages` and supply prior messages and vectors as needed. The returned `TurnComputation` exposes the
measurements and updated state for the host to use on the next call.
The OpenAI-compatible gateway uses the messages supplied on each request.
Send relevant prior turns even when reusing a conversation ID.

Read `signals` and `embedding_signals` for measurements and `profile` for
[continuous comparisons](docs/DIAGNOSTICS.md). On a first turn, comparisons
requiring prior exchanges are unavailable.

## Set up and run the console

Create an independent Python 3.13 environment from the root requirements.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python -c 'import sys, echo_collapse; print(sys.prefix, echo_collapse.__file__)'
```

Check that both paths are inside the repository. For OpenAI, put `OPENAI_API_KEY=...`
in the repository's private `.env` (mode 600) or export it in the shell. The console
reads plain key-value lines without overriding exported variables. Keep
`.env`, `.venv/` and `logs/` out of Git. Startup can make embedding calls.

```sh
./start_service.sh
```

The launcher resolves its own directory with `realpath`, uses that checkout's
`.venv/bin/python`, and clears inherited Python paths. It leaves existing
listeners alone. Export `PORT`, `EC_HOST` or `EC_RELOAD` in the shell to
override the defaults of 8000, 127.0.0.1 and reload off.

For a keyless smoke test, run
`env -u OPENAI_API_KEY EC_CONSOLE_LOAD_DOTENV=0 ./start_service.sh`.
The local fallback can echo the prompt. To verify a model-backed turn, provide
a key, start with `EC_LOCAL_FALLBACK=0 ./start_service.sh` and check that the
reply answers a synthetic question rather than echoing it.

## Verify startup and a turn

The local console shares one in-memory conversation across browser tabs.
Reset clears active context. Closing a tab leaves it in memory. The console
saves turns locally for review and calibration by default, including text.
Cross-turn embedding caching is off by default.

In a second terminal, check the listener and its
working directory with `lsof -nP -iTCP:8000 -sTCP:LISTEN` and
`lsof -a -p <PID> -d cwd`. On macOS the process name
may show the framework Python. Check loaded extensions with
`lsof -p <PID> | grep '/.venv/'` for the environment path.

1. Open [the console](http://127.0.0.1:8000/). A 200 confirms page rendering.
2. With EC enabled, send a synthetic prompt such as `EC smoke 123`. Check
   for a new assistant reply and a version 5 `profile` with 14 comparisons,
   sample counts and 18 [experimental interactions](docs/DIAGNOSTICS.md#experimental-interactions).
   Missing values appear as `null`. The interactions have no effect on adequacy.
   The form posts `user_input` to `/send`. This handler can render an error
   or cancellation with HTTP 200, so inspect the response body.
3. Confirm that `paper_signals` has 25 keys and `embedding_signals` has nine.
   Check `profile` for comparisons and missing inputs. Reset and
   confirm that the chat is empty and the saved turn remains available in
   [review](http://127.0.0.1:8000/review).

## Run the engineering tests

From the repository root, install the test dependencies and run the full suite.

```sh
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

Use pytest so both function-based and unittest tests run with the shared
fixtures. The suite disables OpenAI credentials and console dotenv loading
before collection. Each test runs in a temporary directory with its own
configuration and logs.

The suite covers the runtime, gateway, console, review and calibration.
[Release tests](tests/test_release.py) check session isolation, explicit
context and persistence across resets.

## Review and calibration history

The default launch saves prompts, replies, measurements, profiles and
gate decisions and reviewer feedback in `logs/annotations.jsonl`. Reviewers assess the answer
and record their confidence. The [calibration report](http://127.0.0.1:8000/review/calibrate-report)
counts adequate, inadequate and pending reviews separately from historical
routing records. Existing detector logs remain readable. These counts
describe human judgments. They do not measure EC accuracy.
Reset clears active context. **Exclude card** hides a card and excludes it
from calibration while leaving its text on disk. Keep logs private.

- `./start_service.sh` saves console turns only by default.
- `EC_EVALUATION=0 ./start_service.sh` disables saving and hides existing
  records for this run. The files remain intact.
- `EC_EVALUATION=1 ./start_service.sh` also enables gateway evaluation and
  gateway trace logging. Use it only when you intend to retain external turns.

The standalone controller remains stateless in all three modes.

## Configuration

Startup validates `config/anchors.json` for the observation signals.
Set `EC_ANCHORS` in the shell before import to select a different file.
Only historical calibration uses `config/runtime_thresholds.yaml` and
`config/interventions.yaml`. The report uses `scripts/calibrate.py` and
`config/calibration.yaml`. Neither routing schema controls live turns.

## Release checks

- Run the test suite and verify a model-backed turn, its diagnostics, the
  saved review card and the calibration report. Assess rewrite quality and
  calibration accuracy separately.
- Review staged files and outgoing commits. Keep credentials, local
  environments, conversations, logs, datasets, judging outputs and research
  experiments out of the release. Include only aggregate paper findings.
- Confirm the Git author, repository visibility and push access to
  [Echo-Collapse-Dev](https://github.com/laniangela/Echo-Collapse-Dev).
  Verify the remote URL and use `git push --dry-run` with the intended
  remote and branch before publishing.
