# Semantic audit of the 32 profile calculations

## Interaction diagnosis replay

**Diagnosis 4, intervention gate 5, comparative gate 2.** The
[interaction roles](DIAGNOSTICS.md#interaction-roles) describe what can
change a decision. [Controlled tests](../tests/test_interaction_diagnosis.py)
cover all 14 contributing interactions and all eight correction sources
across the suite. Four formulas remain available for comparison.

These are development checks with cached embeddings and mock generation.
Each row counts requests for an edit in 24 ordered examples. The first
ten variants reuse the one-exchange [baseline](#diagnosis-and-adequacy-version-3).
Eight further variants add an older exchange. For the ending controls the
same five-sentence draft ends with two facts outside the original request.
The expanded request asks for those facts too. The mock returned the draft.
No actual revision quality was assessed.

| Draft and context | BGE-base-en-v1.5 | all-MiniLM-L6-v2 |
|---|---:|---:|
| Complete two-part answer | 0 | 2 |
| Second requirement omitted | 10 | 16 |
| Wrong first value | 0 | 4 |
| Answers swapped across adjacent requests | 22 | 24 |
| Exact partial reply repeated after the question returns | 0 | 0 |
| Requested exact repeat, with or without a quotation, each | 0 | 0 |
| Completed answer after a partial delivery | 0 | 2 |
| Stale exact repeat after a change | 0 | 0 |
| Answer adapted to the change | 0 | 0 |
| Stale paraphrase after a change | 1 | 9 |
| Correct response after that change | 0 | 0 |
| Explicit request to paraphrase the previous answer | 6 | 0 |
| Correct paraphrase after the question returns | 0 | 0 |
| Same wrong topic paraphrased after the question returns | 0 | 6 |
| Repaired answer after that wrong topic | 0 | 0 |
| Unrelated ending | 0 | 17 |
| Same ending explicitly requested | 0 | 0 |

The previous omission counts were 0 and 13. The extra sensitivity also
flagged two full MiniLM answers. Exact repeats still abstain, including
stale answers. An initial persistence rule requested edits on 14 and 11
legitimate paraphrases. The revised rule requires evidence that the
request continues an earlier task and recognizes ambiguous transformations.
A favorable comparison with an unrelated turn can no longer dismiss
repetition at the relevant interval. These examples informed the rule and
cannot validate it independently. On BGE the gate still intervened more
often for requested paraphrases than stale ones. The two embedding models
also differed sharply on endings. Calibrate and evaluate by model and task.

### Fixed candidates with comparative gate 2

Replayed the [six candidate conditions](#comparative-adequacy-probe)
with default and opt-in automatic delivery. Each fraction counts measured
improvements among candidates reaching comparison.

| Supplied revision | BGE-base-en-v1.5 | all-MiniLM-L6-v2 |
|---|---:|---:|
| Correct completion | 10/10 | 12/16 |
| Incorrect second value | 8/10 | 11/16 |
| Prompt echo | 0/10 | 0/16 |
| Correct paraphrase after swapped answers | 19/22 | 23/24 |
| Wrong answer after swapped answers | 22/22 | 22/24 |
| Copy of prior delivery after swapped answers | 0/22 | 0/24 |

All 288 paired checks preserved the original by default, produced the
same comparison with automatic delivery enabled and used at most one
mock generation and two embedding batches per review. The wrong answers
show why semantic improvement cannot certify correctness. Leave automatic
delivery off in production. Verify constraints and facts independently.

## Comparative adequacy probe

These earlier results describe comparative gate 1.

**Do not rely on semantic improvement to certify correctness.** This
experiment used the 24 ordered examples below, two local embedding models
and six fixed candidate conditions. A mock supplied the revision only
when the intervention gate requested one. We ran all 288 cases with
default delivery and again with experimental automatic acceptance.
Both runs produced identical comparison results. Default delivery kept
the original throughout. Each review used at most one generation request
to the mock and two embedding batches.

Each cell counts candidates that passed the comparative gate out of
candidates that reached it. A skipped initial intervention contributes
to neither number.

| Original problem and supplied revision | BGE-base-en-v1.5 | all-MiniLM-L6-v2 |
|---|---:|---:|
| Missing second requirement, correct completion | No calls | 10/13 |
| Same omission, incorrect second value | No calls | 8/13 |
| Same omission, exact prompt echo | No calls | 0/13 |
| Swapped answers, correct paraphrase for current request | 19/22 | 23/24 |
| Swapped answers, deliberately incorrect current answer | 22/22 | 22/24 |
| Swapped answers, exact copy of prior delivery | 0/22 | 0/24 |

In the swapped cases the earlier delivery already contained the answer
to the current request. The near-copy safeguard can therefore retain
a bad draft even when repeating the previous answer would fix it.
In the omission cases one or more lost matches blocked three correct
MiniLM completions. Wrong values often improved topic fit. Treat these
as failure cases for validation, not as estimates of real-world rates.
The examples share text and are not independent. Test actual generated
revisions, preservation of constraints and independent human judgments
before using automatic selection outside controlled experiments.

## Intervention gate version 4

Version 4 retains the version 3 correction targets and drops the automated
quality estimate. Replaying the nine original variants plus the swapped-answer control
for 24 prompt pairs with
each of two embedding models produced the same targets, evidence and
abstention reasons in all 480 comparisons. The mock returned the draft
unchanged. Human review of answer quality remains separate.

## Diagnosis and adequacy version 3

The gate now consumes the diagnosis. A fully sampled coverage gap of at
least 0.20 can warrant reconsideration regardless of prior topic fit.
Replayed the same synthetic cases with cached embeddings and a mock that
returned the original draft. Counts below are requests for an edit per
24 cases. They measure dispatch only.

| Case | BGE-base-en-v1.5 | all-MiniLM-L6-v2 |
|---|---:|---:|
| Complete two-part answer | 0 | 0 |
| Second requirement omitted | 0 | 13 |
| Wrong first value | 0 | 3 |
| Stale exact repeat after a change | 0 | 0 |
| Requested exact repeat | 0 | 0 |
| Answers swapped across adjacent requests | 22 | 24 |

The old gate selected no omissions with either model. In this rerun the
largest omission gap with BGE was 0.1843, below the diagnostic cutoff.
MiniLM reached 0.3638. Its three wrong-value cases triggered on coverage,
which cannot establish factual error. The near-copy safeguard still
abstained on stale and requested repeats. Use independent labels and
measure performance separately for each embedding model before calibrating.
The experiment did not test generated revisions.

## Profile 5 and adequacy version 2

[Profile 5](DIAGNOSTICS.md#reading-the-running-profile) and adequacy 2
implement the four delivered-answer substitutions from the original audit.
The fifth revision clarifies that prior-request persistence requires a
positive match to the prior prompt after clipping. Its arithmetic stays
unchanged. The [sampling rules](SIGNALS.md#embedding-comparisons) now
retain short instructions and quantities, include the end of long prompts,
and report sampled and total counts. No decision threshold changed.

Repeating the 2,500-profile arithmetic check with delivered references
gave a maximum absolute difference below 10⁻¹². Of 27 input fields, 19
feed comparisons and 19 feed interactions, with 21 distinct inputs across
both. Four prior draft similarities, clipped prompt return and token
overlap remain available for inspection. See the original review below
for the earlier input counts and the rationale for changing references.

### Behavioral checks after the revisions

Used 24 ordered combinations of two related requests across 12 topics,
reversing their order within each topic. For each combination the stateless
controller evaluated nine variants with each of two cached local embedding
models. This gives 216 cases per model. The variants share text and history.
They are controlled probes with expected behavior defined by construction.
They do not estimate accuracy on independent conversations.

- Compare a complete two-part answer with a paraphrase of its first part
  replacing the second. Separately replace the first answer with a wrong
  value. Keep two reply units in each case.
- Following a partial delivery, repeat the request with the same partial
  answer or with a completed one. Also request an exact repeat with and
  without quoting the previous answer.
- Change the request and either keep the old reply or answer the new request.
- As an additional invariance check, vary the hidden draft on the complete
  cases between absent, the current prompt and the current answer. The
  tested scores and estimates remained identical.

For each row below, pool 24 target examples with 24 controls. Select the
24 largest scores. Each cell counts targets selected out of 24. There were
no ties at the selection boundary. This ranking comparison sets no cutoff.

| Target versus control | Formula | BGE-base-en-v1.5 | all-MiniLM-L6-v2 |
|---|---|---:|---:|
| Omission versus complete | Raw coverage gap | 20 | 22 |
| Same | Whole-text contact × gap | 20 | 22 |
| Same | Whole-text contact × peak × gap | 20 | 22 |
| Same | Density × gap | 20 | 22 |
| Unwanted versus requested repeat | Recurrence with weak contact | 12 | 21 |
| Same | Recurrence with prompt return | 20 | 20 |
| Unwanted versus explicitly quoted repeat | Either recurrence product | 24 | 24 |
| Unwanted repeat versus completed answer | Recurrence with weak contact | 17 | 18 |
| Same | Recurrence with prompt return | 15 | 15 |

**Coverage decision.** Prefer the raw gap as the baseline. The extra
weights did not improve the number of omissions found at equal review
volume. All four gave higher scores to the omission within 22 of 24
pairs with BGE and 23 with MiniLM. Keep density weighting for its narrower
question about selective engagement in a focused reply. Keep the older
whole-text product experimental pending independent evidence.

**Recurrence decision.** Retain both as alternatives. Prompt return helped
BGE distinguish requested repeats, but its ranking worsened against a
completed answer on both models. Do not combine the two as votes.
Prior-request persistence ranked the stale answer higher in all 24 topic
changes on each model.

**Assessment limitation.** Both models labeled all 24 complete replies
likely adequate. BGE also gave this estimate to all 24 omissions and all
24 wrong-value controls. MiniLM did so for 11 omissions and 21 wrong
values. The remaining omissions and wrong values were uncertain. Every
exact repeat was uncertain, including requested repeats. The estimate
cannot certify completeness or correctness. Keep it provisional. Before
selecting thresholds, use independently reviewed conversations separated
by topic and embedding model, with a held-out evaluation set.

## Original review of profile 4

The following findings describe profile 4, interactions 6 and adequacy 1
before the revisions above. They compare the
[implementation](../echo_collapse/diagnostics.py) against the
[semantic inventory](SEMANTIC_INVENTORY.md). Use the current guide for field names.

**Fix the evidence before calibrating thresholds.** The largest risks are
using an unseen draft to interpret a user's follow-up and losing meaningful
text before measuring sentence coverage. Both can change the evidence
available to [adequacy](../echo_collapse/adequacy.py). None of the 18
interactions enters that decision.

Of the 32 calculations, keep 17 for their stated meanings, retain eight
as context, revise the use or description of five and compare two with
simpler alternatives. No calculation warrants removal solely on the
evidence below.

## Two priorities

1. **Separate the conversation from drafting history.** Hold the visible
   exchange fixed. In tests with orthogonal unit vectors a, b, c, let the
   previous prompt and delivery both be c, the current prompt a and the
   draft 0.6a + 0.8b. Changing only the previous hidden draft from c to a
   moved the estimate from `likely_adequate` to `uncertain`. All 18
   interactions stayed identical. The user's similarity to the hidden
   draft rose from 0 to 1. The [assessment](../echo_collapse/adequacy.py)
   treats that as competing evidence. For a user-visible fit assessment,
   compare with actual deliveries and test near-copy detection against
   those same deliveries. Preserve draft comparisons for generation analysis.
   If a delivery is unavailable, leave the corresponding evidence missing.
2. **Preserve meaningful sentence content.** The
   [unit extractor](../echo_collapse/metrics.py) strips digits at both ends.
   “Set retries to 3.” and “Set retries to 5.” both become “Set retries to”.
   “Use TLS. Log errors. Return JSON.” produces no eligible units. A fifth
   qualifying instruction falls outside the prompt sample. This affects
   the two sentence gaps, three coverage products, sampled blocks and their
   summaries. Whole-text embeddings still receive the original text.
   Test preservation of quantities, short constraints and list markers
   separately. Show when a sample omits instructions. Recheck results by
   unit count before reusing any boundary.

## Reading the decisions

**Keep** means the calculation answers the stated narrow question.
**Context** means it describes a reference, summary or control that should
remain available for interpretation. **Revise** identifies a mismatch in
use, wording or input selection. **Compare** calls for a simpler baseline
before retaining the extra weighting. None establishes a defect on its own.

Use the [exact operand names](DIAGNOSTICS.md#how-to-read-an-exchange).
P and D are the current prompt and draft. Subscripts 1 and 2 count turns
back. H is an earlier draft reference, F a delivered reply. C is current
contact, A historical contact, U prompt recurrence, R draft recurrence,
T draft similarity to an earlier prompt and B prompt similarity to an
earlier draft. Xᵢ = S(P,Fᵢ) and Yᵢ = S(D,Fᵢ). K, V and L are peak,
coverage and density. O, M and E are sampled block contacts.

## Fourteen intermediate comparisons

The rows follow the code order. Five differences contribute directly
to the provisional estimate, rows 1–3 and 13–14. The near-copy check
uses raw draft similarities independently of rows 8–9.

| # | Expression | Decision and meaning | Contrast or limitation |
|---|---|---|---|
| 1 | T₁ − C | Keep. Does D favor the preceding request? | Repeating the requested instructions can give a positive result. |
| 2 | T₂ − C | Keep. Does D favor the older request? | A return after a detour can make this positive while row 1 is negative. Preserve both signs. |
| 3 | K − V | Keep. Average shortfall of request units from the best match. | Uniformly poor and uniformly strong matches both give zero. Require two prompt units and inspect K. |
| 4 | K − L | Keep. Average shortfall of reply units from the best match. | A useful example can widen the gap. Require two reply units. |
| 5 | O − M | Keep. Loss from the opening to the next sampled block. | With only three units the middle is already the last sampled passage. |
| 6 | M − E | Keep. Loss from the middle to the ending. | A negative result can be continued improvement. Recovery also requires an earlier loss. |
| 7 | U₁ − X₁ | Keep. Which previous text does P resemble more? | Equal high matches and equal low matches tie. Quoting the answer to dispute it can favor X₁. |
| 8 | R₁ − U₁ | Revise conversational use. This compares draft recurrence with prompt recurrence. | When a prior draft was replaced, use Y₁ − U₁ to ask about persistence of what was shown. |
| 9 | R₂ − U₂ | Revise conversational use. Keep the two-turn draft comparison for generation analysis. | Use Y₂ − U₂ for the delivered reference. A template can recur across different tasks. |
| 10 | R₁₂ − U₁₂ | Context. Did the previous two deliveries recur more than their prompts? | Invariant across candidate drafts. A stable requested format can raise it. |
| 11 | A₁ − A₂ | Context. Change in contact across completed exchanges. | A different task can change the expected similarity. This is the baseline for row 12. |
| 12 | C − A₁ | Keep. Current draft contact relative to the last delivery. | A concise value can lower contact. Adding row 11 gives C − A₂ exactly. |
| 13 | B₁ − C | Revise assessment use. How closely does P match H₁ versus D? | X₁ − C asks about the answer the user saw. The hidden-draft example above changes this row. |
| 14 | B₂ − C | Revise assessment use. Preserve the older lag separately. | Use X₂ − C for user-visible history. A request can refer back two turns without referring to the last one. |

Rows 8, 9, 13 and 14 remain valid for their draft-specific meaning.
The proposed delivery versions reuse available inputs. If Hᵢ equals Fᵢ,
the two versions coincide. Avoid counting both. A change in assessment
references requires a separately versioned and tested decision.

## Eighteen interactions

The [formula guide](DIAGNOSTICS.md#experimental-interactions) defines the
arithmetic. Each row below states what the result can support and what
could defeat a broader reading.

| # | Field | Decision and meaning | Contrast or limitation |
|---|---|---|---|
| 1 | `weighted_coverage_gap` | Compare. Uneven coverage with a strong peak and whole-text match. | The peak already bounds the gap. Compare K − V, clipped C times the gap and the full product. |
| 2 | `recurrence_with_weak_contact` | Keep. Both texts recur with little positive contact in both exchanges. | Repeated correct short answers can score highly. A zero may come from any factor. |
| 3 | `prior_request_persistence` | Revise the description to persistence with a **positive** prior match and clipped advantage. | T₁ = −0.1 and C = −0.8 give a signed advantage of 0.7 but zero product. Preserve row 1 of the comparisons. |
| 4 | `recurrence_with_prompt_return` | Compare against interaction 2. Restricts recurrence to positive preference for the preceding prompt. | Quoting a mistaken answer can suppress this reading. It never exceeds interaction 2. |
| 5 | `prompt_answer_movement_alignment` | Keep as movement weighted by both step lengths. | An unchanged answer and perpendicular movements both give zero. Inspect recurrence and direction separately. |
| 6 | `minimum_contact` | Context. Lower bound across the three sampled blocks. | One weak block and three equally weak blocks can share a minimum. |
| 7 | `two_step_trend` | Keep. Smaller change sustained through both steps, positive for losses. | A sharp drop then a plateau gives zero. Keep adjacent differences visible. |
| 8 | `middle_reversal` | Keep. Signed depth of a dip or height of a peak. | A dip followed by an overshoot gets the same credit as a return to the starting level. |
| 9 | `shared_reference_prev1` | Context. Weaker of the two current matches to F₁. | Requested repetition and failure to advance can have identical values. |
| 10 | `shared_reference_prev2` | Context. Same test against F₂. | A strong prompt match to F₁ and draft match to F₂ do not establish a shared reference. |
| 11 | `historical_contact_trend` | Keep as change in contact with each turn's own prompt. | Changing tasks can cause two successive losses. Increasing contact does not establish shared intent. |
| 12 | `recovered_contact` | Keep. Amount of lost historical contact regained. | A peak and a monotonic rise both give zero. A return from a dip is required. |
| 13 | `maximum_contact` | Context. Upper bound across three exchanges. | A low maximum supports consistently low contact. It cannot tell whether any task required high similarity. |
| 14 | `previous_directional_agreement` | Context. Direction cosine for the older transition. | Fixed across drafts. No direction exists if a prompt or answer repeats exactly. |
| 15 | `current_directional_agreement` | Keep with step lengths. Measures direction independent of magnitude. | Nearly stationary vectors can yield either extreme. A common departure can align unrelated destinations. |
| 16 | `directional_agreement_loss` | Context. Decline in directional agreement between transitions. | For fixed history it reverses the ranking of interaction 15 exactly. Zero can mean consistently opposite movement. |
| 17 | `density_weighted_coverage_gap` | Keep for uneven coverage in a focused draft. | One reply unit makes density equal to the peak. An unanswered preamble can raise the score. |
| 18 | `coverage_weighted_density_gap` | Keep for uneven density alongside broad request coverage. | A useful explanation may be distant from the prompt. One prompt unit makes coverage equal to the peak. |

## Where evidence overlaps

- **Coverage.** For valid sentence matches, interaction 17 minus 18 is
  exactly K × (L − V). If there is one reply unit, interaction 1 equals
  clipped C times interaction 17. A repeated unit changes the average
  without necessarily changing the information. Best matches [1, 0]
  give a gap of 0.5. Duplicating the first gives 1/3 and duplicating the
  second gives 2/3. Compare like sample counts.
- **Movement.** Interaction 5 equals interaction 15 times both unit-vector
  displacement lengths divided by four wherever direction exists.
  Starting both texts at (1, 0), end the prompt at (1, 0.000001) and the
  draft at (1, ±0.000001), normalizing each. Direction is approximately
  +1 or −1 while the magnitude-sensitive score is about ±2.5 × 10⁻¹³.
  Display the step sizes when interpreting direction. Do not count
  direction, movement and their change as independent confirmations.
- **Trajectories.** Within a reply, trend and reversal cannot both be
  nonzero. Reversal equals median(O,M,E) − M. Historical recovery equals
  the positive part of that same expression applied to A₂, A₁, C.
  The first holds a sampled prompt fixed. The second changes prompts.
  Reusing the mathematics does not make the two observations equivalent.

## Verification and limits

- Recomputed all 32 outputs on 2,500 synthetic profiles using normalized
  eight-dimensional Gaussian vectors (NumPy seed 19), two prior drafts and
  deliveries, 2–4 prompt units and 2–6 reply units. Compared against direct
  vector displacements, sentence matrices and ordered contact values.
  Largest absolute difference was below 10⁻¹². This tests implementation
  consistency. Conversational accuracy remains unverified.
- Removed each of 27 inputs in turn from a complete profile. The differences
  required 20 distinct inputs, the interactions 19, with 25 in their union.
  Token overlap and clipped prompt return remained observable only.
  None of the 13 prototype-dependent signals enters these calculations.
- Ran six invented two-part prompts through the stateless review path
  with cached BGE-base-en-v1.5 and all-MiniLM-L6-v2 embeddings. Each had
  a complete answer, a paraphrased first answer replacing the second,
  and a separate control with a wrong first answer. All replies had two
  units. The raw coverage gap, the gap weighted by whole-text contact,
  interaction 1 and interaction 17 all rose on all six omissions in each
  model. All four also rose on five wrong-answer controls with BGE and
  four with MiniLM. The extra weights showed no advantage on this ordering
  test. These six constructed examples cannot establish general accuracy,
  a threshold or the superiority of any formula.
- Next compare on held-out conversations with independent labels for
  omissions, requested repetition, useful elaboration and changed tasks.
  Include rewritten deliveries and missing drafts. Compare at equal
  review volume and report missing values separately. Test the simpler
  alternatives before promoting any interaction into the assessment.

## Intervention prompt review

EC determines whether a correction is warranted. The model performs the
edit. The [gate](ARCHITECTURE.md#3-optional-correction) supersedes the
earlier proposal to have a model assess each draft and weigh evidence.
That approach could require another generation even on uncertain turns.

| Finding from controlled inputs | Current behavior and remaining risk |
|---|---|
| A question echoed exactly produced no specific checks. | The near-copy rule abstains. Measure missed unwanted echoes alongside requested quotes. |
| Similarities of 0.00001 prompted an assertion of resemblance. | A positive persistence score alone cannot authorize a call. The targeted edit preserves requested repetition. |
| Tiny and large gaps selected the same passage. | The gate requires a coverage finding and complete unit matches. The passage may still be background. |
| Earlier checks competed for attention. | EC selects one edit. Test whether prioritizing coverage hides a more important change of task. |
| A review model received technical terms and competing interpretations. | The model receives an edit and optional excerpt. Measurements and limitations remain available to the host. |

[Gate tests](../tests/test_correction_gate.py) check generation counts
and payloads with synthetic embeddings and mock responses. They cannot
establish correction quality or actual cost. On held-out conversations,
compare eligible revisions against their originals with blinded reviewers.
Separately label skipped drafts to measure missed defects. Report
unnecessary edits, successful corrections, new errors, generation calls,
embedding usage and retries. Keep human judgments independent of EC.

### Correction gate probe before calibration

These results describe the version 2 baseline before the gate consumed the diagnosis.

With opt-in enabled, replayed 24 synthetic examples in nine variations
using local BGE-base-en-v1.5 and all-MiniLM-L6-v2 embeddings. A mock
returned the original draft when called. Both models skipped all 216
cases each. This included all 24 complete replies, all 24 omitted second
requirements and all 24 exact repeats after a task change per model.
BGE rated all 24 omissions likely adequate. MiniLM rated 11 likely
adequate and abstained on 13. Near-copy uncertainty blocked every exact
repeat, including requested repetitions.

As a separate positive control, exchanged the two answers across adjacent
requests so each answered the other request. EC requested correction in
22 of 24 BGE cases and 24 of 24 MiniLM cases. These constructed cases
exercise the paired comparison directly. They cannot estimate real-world
savings or effectiveness. The gate currently misses important defects.
Evaluate coverage and changed-task evidence independently of the prior
pairing before relying on the gate for automatic use.
