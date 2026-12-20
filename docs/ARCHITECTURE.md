# Echo Collapse architecture

EC’s primary goal is to assess **conversational adequacy**. How well does a
draft address the current request while respecting relevant prior context?
The assessment should stand on its own. The host can use it without
requesting another answer. Redrafting is an optional application.

**Implementation status.** The [continuous controller](../echo_collapse/continuous.py)
returns defect evidence and a separate provisional adequacy estimate.
Both read the same profile. The [provisional rule](DIAGNOSTICS.md#automated-adequacy)
needs independent validation. A host can permit a correction with
`reconsider=True`. EC decides whether to request one using the measured
relationships. The host decides whether to accept a revision. The console, gateway
and `ECController` deliver the original draft with no automatic redraft. See the
[runnable example](../README.md#review-a-draft-with-continuous-diagnostics).

## Assessment and optional redrafting

| Layer | Responsibility | Output |
| --- | --- | --- |
| Measurement | Measure the prompt, draft and available history. | Values and input availability |
| Diagnostics | Calculate continuous relationships. | Signed comparisons and interaction formulas |
| Defect assessment | Describe potential problems, competing evidence and limits. | Magnitudes with supporting observations and uncertainty |
| Adequacy | Estimate conversational fit using the existing provisional rule. | An estimate with reasons for support, concern or uncertainty |
| Optional correction | When enabled and warranted, give the model one targeted edit. | The original draft or a proposed revision |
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

#### Defect assessment

The [assessment layer](../echo_collapse/defect_assessment.py) evaluates
the current draft against the request and visible history. It keeps
evidence for a possible defect separate from evidence favoring the
current pairing. It preserves the size of each observation and explains
when a comparison is unresolved. A shared margin avoids counting two
comparisons against the same current similarity as independent votes.

[Version 2](DIAGNOSTICS.md#defect-assessment) adds no model calls, routing
categories, severity cutoffs or automatic corrections. Both the initial
draft and a remeasured candidate receive an assessment. The initial
assessment informs optional reconsideration. The provisional adequacy
estimate stays outside the model request. Calibration and delivery remain separate.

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

The [continuous controller](../echo_collapse/continuous.py) measures first.
Without opt-in it stops at `measured`. With `reconsider=True`, EC requires
`likely_inadequate` and a matching defect observation. It returns `skipped`
otherwise. First turns, near copies, conflicting evidence and hash vectors
abstain under the existing adequacy rule. This can miss genuine omissions
and unwanted repeats. No model resolves uncertain cases.

The gate uses the same comparisons as adequacy. Agreement between these
layers is not independent confirmation. There are two eligible situations.

1. Both cross-turn comparisons clear the existing contrary margin for the
   same prior exchange, and its paired defect margin is positive.
2. Both whole-text and best unit contact are weak, joint shortfall is
   positive and the request favors a prior delivery by the existing margin.

EC selects one instruction. If the existing coverage rule also flags a
gap, prioritize completion and optionally quote the uniquely weakest
request unit as data. Otherwise use the largest qualifying paired margin
to focus the edit on the current task. Persistence at that lag adds a
reminder to update reused material while preserving requested repetition.
If only the second situation applies, use the strongest qualifying prior
delivery to resolve references. A positive experimental score alone cannot
trigger generation.

The model receives host instructions, supplied visible exchanges, the
current request, draft and targeted edit. It returns only a reply. Scores,
diagnostic judgments, hidden drafts and acceptance decisions stay outside
the correction message. EC makes one logical generation request for an
eligible draft. Provider retries and fallback can add network attempts.
Embeddings may incur costs even for skipped turns. Remeasurement never
starts another correction cycle.

### 4. Verification

Hold the request, prior context, measurement settings and embedding model
fixed. Remeasure the revision before advancing the conversation. Compare
available values side by side. `defect_changes` reports revised minus
original for each measured assessment value. A missing side gives `None`.
For signed margins a negative change favors the current pairing or ending. A comparison that disappears because a reply
became shorter supplies no evidence of improvement.

Assess separately whether the revision answers the request, retains correct
details and constraints, and avoids new errors. A smaller difference between
two similarities cannot establish that the answer improved. Keep the draft
available when the evidence is inconclusive.

The result exposes `original_reply`, `candidate`, `reply`, `before`, `after`,
`changes`, `interaction_changes`, `defect_changes` and `decision`. Each change is the revised value minus its
original value, or `None` if either side is missing. The default client
disables cross-turn embedding caching and fallback to another embedding
model. A host supplying a custom client must keep the embedding space fixed.

| Decision | Result |
| --- | --- |
| `measured` | Only the original profile was requested. |
| `skipped` | The host enabled correction and EC withheld generation. |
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

New review cards preserve both assessments inside the profile.
The review form keeps both hidden so reviewers can independently record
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
