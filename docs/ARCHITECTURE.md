# Echo Collapse architecture

EC’s primary goal is to assess **conversational adequacy**. How well does a
draft address the current request while respecting relevant prior context?
The assessment should stand on its own. The host can use it without
requesting another answer. Redrafting is an optional application.

**Implementation status.** The [continuous controller](../echo_collapse/continuous.py)
returns a descriptive profile with an automatic, provisional adequacy estimate.
The [initial rule](DIAGNOSTICS.md#automated-adequacy) needs independent
validation. The estimate never triggers a redraft. A host can request a redraft with
`reconsider=True` and decide whether to accept it. The console, gateway
and `ECController` deliver the original draft with no automatic redraft. See the
[runnable example](../README.md#review-a-draft-with-continuous-diagnostics).

## Assessment and optional redrafting

| Layer | Responsibility | Output |
| --- | --- | --- |
| Measurement | Measure the prompt, draft and available history. | Values and input availability |
| Diagnostics | Interpret continuous relationships in light of the request. | A profile, provisional estimate, evidence for and against adequacy, and uncertainty |
| Optional correction | On explicit request, give the model the evidence and one general instruction. | The original draft or a proposed revision |
| Verification of a redraft | Remeasure the revision and let the host assess its quality. | A comparison of the two answers and a delivery decision |

### 1. Measurement

The host supplies the prompt, draft and relevant prior context. It owns
conversation state. Review records stay separate from active context.

The [signal inventory](SIGNALS.md) contains 21 conversation-derived measurements
eligible for diagnostics. A formula uses the inputs its meaning requires.
There is no quota for coverage or weighting. The continuous controller
excludes the 13 prototype-dependent measurements. Their influence must be
zero throughout the target flow, including through derived scores, prior
routing decisions, accumulated state and vetoes. Keyword lists and model
judgments also stay out of the continuous calculations.

### 2. Diagnostics

The [semantic inventory](SEMANTIC_INVENTORY.md) defines the relationships
that guide formula design. Version 5 exposes 14 signed differences as
intermediate mathematical components. A diagnostic can combine components
and measurements when their joint behavior answers a distinct question.
Eighteen such interactions are experimental. The current adequacy rule still
reads selected components and measurements directly. Thresholds enter
only at assessment.

Preserve the direction, magnitude, operands, time interval and availability
of each [relationship](DIAGNOSTICS.md). Record the formula version so a
reviewer can reproduce the comparison. Multiple relationships can coexist
or point in different directions. Shared operands can make several values
move together. Counting them as votes would overstate the evidence.

#### Conversational adequacy

The assessment explains which observations support the draft,
which raise concerns and what the evidence leaves unresolved. Preserve
competing interpretations without assigning named defect or intervention
categories. Missing history limits what EC can assess. It supplies no
evidence for either conclusion.

For example, repeating “Open Settings” can satisfy “Repeat the first step”
and fail “Settings is open. What comes next?” The same high answer
similarity occurs in both cases. The request determines whether repeating
the step is useful. When the measurements cannot distinguish the cases,
report uncertainty.

Embedding relationships alone cannot establish factual accuracy, logical
validity or satisfaction of every requirement. The shared profile builder runs
[assessment version 2](../echo_collapse/adequacy.py) on its existing inputs.
At both lags the reference is the delivered answer. Prior draft similarities
remain available for inspection only. The result is separate from the human
response verdict. The host decides
whether further action is warranted.

### 3. Optional correction

When the host requests a redraft, send the current request, relevant
conversation context, original draft and measured relationships together.
The controller excludes the assessment and experimental products from the model input.
It calls `chat_json` with one [general instruction](../echo_collapse/continuous.py)
and a single reply field. It passes the numeric profile separately from
the conversation. The prompt includes no route labels, category-specific
templates, or hidden earlier draft text. The model can return the original
draft unchanged. No additional model judge runs.

### 4. Verification

Hold the request, prior context, measurement settings and embedding model
fixed. Remeasure the revision before advancing the conversation. Compare
available values side by side. A comparison that disappears because a reply
became shorter supplies no evidence of improvement.

Assess separately whether the revision answers the request, retains correct
details and constraints, and avoids new errors. A smaller difference between
two similarities cannot establish that the answer improved. Keep the draft
available when the evidence is inconclusive.

The result exposes `original_reply`, `candidate`, `reply`, `before`, `after`,
`changes`, `interaction_changes` and `decision`. Each change is the revised value minus its
original value, or `None` if either side is missing. The default client
disables cross-turn embedding caching and fallback to another embedding
model. A host supplying a custom client must keep the embedding space fixed.

| Decision | Result |
| --- | --- |
| `measured` | Only the original profile was requested. |
| `unchanged` | The model returned the draft. No second measurement was necessary. |
| `generation_failed` | The correction request failed or produced no usable text. |
| `verification_failed` | Remeasurement failed. The candidate cannot be accepted. |
| `pending_review` | No host decision yet. Both profiles are available. |
| `rejected` | The host declined the revision. |
| `accepted` | The host explicitly approved the remeasured candidate. |

Only `accepted` changes `reply`. These states describe workflow progress.
Initial measurement errors and host callback exceptions propagate to the
caller. Comparative quality and automatic acceptance rules remain open.

## Runtime boundary

The [controller](../echo_collapse/controller.py) accepts a prompt and optional
draft. For multiple turns the caller supplies a [turn context](../echo_collapse/turn_engine.py).
The [console](../ui_ec_console/app.py) holds an in-memory session. The
[gateway](../echo_collapse/openai_compat/router.py) uses the messages in each request.

With EC enabled, the console calls `Session.one_turn`, then
`_one_turn_with_options` and `run_turn_sync`. The engine generates a draft
once or uses the supplied draft. It computes 34 measurements and passes
eligible inputs to the [shared comparison code](../echo_collapse/diagnostics.py).
The console displays and saves the version 5 `profile`. The 13 observation
signals have no influence on the comparisons or reply.

`ECController.controller()` returns `profile` in place of routing and
grouped evidence fields. Clients should read `profile.comparisons` by
operand name. The 18 experimental interactions stay separate in
`profile.interactions`. They reuse existing vectors and never enter the
adequacy rule. The gateway retains neutral routing headers for compatibility.

## Review history

New review cards preserve the automatic estimate inside the profile.
The review form keeps it hidden so reviewers can independently record
human adequacy and confidence. The report counts
them separately from historical intervention judgments. Prior cards retain
their original review controls and meanings. The historical threshold and
intervention schemas support that report only. New measured turns write
no detector scores.

## Validate adequacy independently

Review the original draft against the request and prior context before
showing reviewers any redraft or routing decision. Include adequate,
inadequate and ambiguous examples with similar measurements. On held-out
conversations, report false alarms, missed problems and uncertain assessments
with counts and rates. A successful redraft alone cannot validate the
assessment of the original.

## Validation checks

- Test with identical drafts and history. Vary prototype scores and prior
  route labels while holding conversation inputs fixed. The profile must
  remain unchanged.
- Review both cases where a redraft helped and cases where the
  original was preferable. Include turns where no revision was requested
  to check for missed opportunities.
- Evaluate on conversations held apart from calibration. Report counts of
  improved, unchanged, worse and uncertain outcomes, plus extra calls and latency.
- Preserve [review history](../README.md#review-and-calibration-history).
  Historical routing verdicts concern earlier decisions. They cannot establish
  whether the general instruction would improve the same answer.
  The [paper findings](FACTOR_FINDINGS.md) supply no correction thresholds.
