# Echo Collapse architecture

EC measures how a draft relates to the current request and visible history.
Its intervention gate answers one question. Does the diagnosis warrant
asking the model to reconsider a particular part of the draft?
The model can retain the draft. Human reviewers assess answer quality.

**Implementation status.** The [continuous controller](../echo_collapse/continuous.py)
computes a diagnosis, then passes it to the intervention gate. The gate
selects at most one finding for reconsideration. The [provisional rule](DIAGNOSTICS.md#automated-adequacy)
needs independent validation. A host can permit a correction with
`reconsider=True`. EC decides whether to request one using the measured
relationships. The comparative gate then decides whether a changed answer
is eligible for delivery. The host controls acceptance. The console, gateway
and `ECController` deliver the original draft with no automatic redraft. See the
[runnable example](../README.md#review-a-draft-with-continuous-diagnostics).

## Assessment and optional redrafting

| Layer | Responsibility | Output |
| --- | --- | --- |
| Measurement | Measure the prompt, draft and available history. | Values and input availability |
| Diagnostics | Calculate continuous relationships. | Signed comparisons and interaction formulas |
| Diagnosis | Apply provisional thresholds to measured relationships. | Evidence, counterevidence, threshold crossings and limits |
| Intervention gate | Decide whether a diagnosed finding warrants reconsideration. | One optional target and the evidence behind the decision |
| Model intervention | When enabled, let the model apply the targeted edit if needed. | The original draft or a proposed revision |
| Remeasurement | Reuse the request and history embeddings. Embed previously unseen revision text and recompute the profile. | Candidate diagnosis and signed changes |
| Comparative adequacy | Test repair of the original concern, preservation, regression and newly diagnosed concerns. | Eligibility for host acceptance |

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
Eighteen such interactions are experimental. Continuous values stay
available before any thresholds are applied.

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

[Version 4](DIAGNOSTICS.md#defect-assessment) applies provisional thresholds
and records every qualifying relationship in `diagnosis.findings`. Each key
identifies a measured magnitude. Fourteen of the 18 interactions can support
or limit a finding. The [other four](DIAGNOSTICS.md#interaction-roles)
preserve alternatives and historical context. Both drafts use the same
rules. Continuous measurements survive even when no finding qualifies.

#### Intervention gate

The gate records evidence of topical fit, reasons to reconsider and
uncertainty. The field name `adequacy` stays stable for existing clients.
Version 5 selects from the recorded findings. A null target can mean EC
found no reason to intervene or lacked enough evidence to decide. Preserve
competing interpretations without assigning named defect or intervention
categories. Missing history limits what EC can assess. It supplies no
evidence for either conclusion.

For example, repeating “Open Settings” can satisfy “Repeat the first step”
and fail “Settings is open. What comes next?” The same high answer
similarity occurs in both cases. The request determines whether repeating
the step is useful. When the measurements cannot distinguish the cases,
report uncertainty.

The [intervention gate](../echo_collapse/adequacy.py) takes the defect assessment
as its only input. A draft can track the current topic better than both
earlier exchanges and still omit a requirement. Those comparisons describe
topic fit. They cannot clear a fully measured coverage finding. The gate
retains both observations so the host can inspect the decision.

### 3. Optional correction

The [continuous controller](../echo_collapse/continuous.py) measures first.
Without opt-in it stops at `measured`. With `reconsider=True`, it returns
`skipped` when `adequacy.target` is empty. Otherwise it converts that
finding into one instruction. The model can leave the draft unchanged.
Near copies and unavailable semantic evidence still cause abstention.

The [decision rule](DIAGNOSTICS.md#decision-rule) selects one of eight
measurement sources. They share the same correction flow. Each source
supplies a concrete edit, with no defect classification or severity label.

1. Prefer a fully measured coverage finding. Preserve answered parts and
   quote a uniquely weak request unit when available. If the ending loses
   contact and density also falls, focus the ending while keeping caveats.
2. For a paired historical margin, address the current task. For persistent
   material, adapt it to changed constraints. For a recurring request with
   weak replies, supply an outstanding result. Preserve requested repetition.
3. For opposed movement, follow what changed. For sustained historical loss,
   finish the current task. For weak contact, give the requested result
   directly and use a prior delivery only when the diagnosis identifies one.

A local finding can survive strong topic fit. For recurrence and persistence,
check counterevidence at the matching exchange. Other historical targets
retain cross-turn conflict checks. Ambiguous transformations can block
historical edits. See the [offline replay](SEMANTIC_AUDIT.md#interaction-diagnosis-replay)
for limits of the provisional rules.

The model receives host instructions, supplied visible exchanges, the
current request, draft and targeted edit. It returns only a reply. Scores,
diagnostic judgments, hidden drafts and acceptance decisions stay outside
the correction message. EC makes one logical generation request for an
eligible draft. Provider retries and fallback can add network attempts.
Embeddings may incur costs even for skipped turns. Remeasurement never
starts another correction cycle.

### 4. Verification

The intervention gate answers whether to spend a generation call.
The [comparative gate](../echo_collapse/comparative.py) runs only after a
changed candidate has been measured. It asks whether the change addressed
the original concern without measurable harm elsewhere. It never requests
another generation or embedding batch.

Hold the request, history and embedding model fixed. Within one review
the controller reuses vectors by exact text, including request units,
earlier exchanges and unchanged reply units. It embeds missing texts
together. Segmentation and sampling run again because an edit can move
the middle and ending blocks. Both profiles use the same formulas.
The comparison tracks the original magnitude and every concurrent finding.
A revision cannot pass by hiding a second concern or losing an interaction
used in the original diagnosis. An ending repair must also improve ending
contact and density. Historical repairs must improve current contact.

The host receives `original_reply`, `candidate`, `reply`, `before`, `after`,
`changes`, `interaction_changes`, `defect_changes`, `comparative_adequacy`
and `decision`. Deltas are revised minus original, or `None` for a missing
side. [Target reduction](DIAGNOSTICS.md#comparative-adequacy) goes in
the other direction so a positive value means less concern.

When the comparison reports `improved`, a supplied host callback has
the final say. It may check facts, required output or constraints that
embeddings cannot verify. Without a callback the original remains in
place unless the host explicitly enables experimental `auto_accept`.
A callback cannot bypass a failed comparison. A candidate never starts
a second correction cycle.

| Decision | Result |
| --- | --- |
| `measured` | Only the original profile was requested. |
| `skipped` | The host enabled correction and EC withheld generation. |
| `unchanged` | The model returned the draft. No second measurement was necessary. |
| `generation_failed` | The correction request failed or produced no usable text. |
| `verification_failed` | Remeasurement failed. The candidate cannot be accepted. |
| `retained` | EC kept the original after a negative or inconclusive comparison. Both profiles remain available. |
| `pending_review` | A candidate passed the comparison and awaits host approval. |
| `rejected` | The host declined the revision. |
| `accepted` | The candidate passed and the host approved it or opted into automatic acceptance. |

Only `accepted` changes `reply`. These states describe workflow progress.
Initial measurement errors and host callback exceptions propagate to the
caller. The [controlled results](SEMANTIC_AUDIT.md#comparative-adequacy-probe)
show why semantic improvement alone is insufficient for factual answers.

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
intervention decision. The gateway retains neutral routing headers for compatibility.

## Review history

New review cards preserve the diagnosis and the gate result inside the profile.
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
conversations, report unnecessary interventions, missed problems and
abstentions with counts and rates. Compare the original and revised
answers separately to measure the benefit of the edit.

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
