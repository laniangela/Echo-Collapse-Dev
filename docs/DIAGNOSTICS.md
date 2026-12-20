# Continuous diagnostics

A diagnostic measures a relationship. For example, a draft may resemble the
previous answer more than the current request resembles the previous request.
That can be useful when the user asks for repetition. The same pattern can
leave a request for the next step unanswered.

**Version 5** reports 14 signed differences, 18 experimental interactions
and the counts of sampled prompt and reply units. Read the [API guide](#reading-the-running-profile)
for field names and migration from earlier profiles. The [diagnosis](#interaction-roles) uses 14 interactions in
joint findings. Four alternatives or historical readings remain available
for comparison. An interaction never authorizes generation by itself.

See the [semantic audit](SEMANTIC_AUDIT.md) for the 32 calculations and
[behavioral checks](SEMANTIC_AUDIT.md#behavioral-checks-after-the-revisions).
Earlier rules missed many incomplete answers in those controls.
Keep human review independent.



## Design principles

Begin with the [semantic inventory](SEMANTIC_INVENTORY.md). Its examples
specify what each proposed diagnostic must distinguish. The 14 signed
differences below are intermediate components. Keep them visible even
when testing a combined formula.

1. State the question before selecting operands. Name the texts compared,
   which turn they came from and whether the user received them.
2. Preserve the operands. A difference of 0.20 can mean 0.90 versus 0.70
   or 0.25 versus 0.05. Subtraction gives direction and relative magnitude
   on a shared scale. It cannot establish absolute closeness.
3. Use a product only when the question requires joint presence. On
   [0, 1], each factor attenuates the others and a zero suppresses the
   entire score. Correlated inputs can amplify the same observation.
   A product has no probability interpretation here.
4. Keep thresholds downstream. A threshold can flag a relationship for
   assessment. Whether it matters depends on the request, competing
   evidence and missing context. Keep the diagnosis separate from the decision to request an edit.

The [paper findings](FACTOR_FINDINGS.md) motivate questions about sentence
alignment, prompt return and answer recurrence. They establish neither
weights nor decision boundaries. The 13 prototype-dependent signals, authored
word lists and model judgments stay outside these calculations.

## How to read an exchange

Let `S(x,y)` mean cosine similarity in a common semantic embedding space.
Use `P` for the current prompt and `D` for the draft being measured. Index
`i` is 1 or 2 turns back. Keep these intervals separate. An apparent
departure from the last request can be a return to the one before it.

| Symbol | Texts or summary | Profile input |
|---|---|---|
| C | S(P,D) | `cosine_user_reply` |
| Uᵢ | S(P,Pᵢ) | `prompt_similarity_prevN` |
| Tᵢ | S(D,Pᵢ) | `original_reply_continuity_with_prompt_prevN` |
| Rᵢ | S(D,Hᵢ) | `original_reply_similarity_prevN` |
| Bᵢ | S(P,Hᵢ) | `reply_prompt_dependency_prevN` |
| Aᵢ | S(Pᵢ,Fᵢ) | `prompt_prevN_final_reply_prevN_continuity` |
| U₁₂ | S(P₁,P₂) | `prompt_recurrence_between_prev1_prev2` |
| R₁₂ | S(F₁,F₂) | `final_reply_recurrence_between_prev1_prev2` |
| S(P,F₁) | Current prompt against the previous delivered reply | `prompt_final_reply_prev1_similarity` |
| S(D,F₁) | Current draft against the previous delivered reply | `draft_final_reply_prev1_similarity` |
| S(P,F₂) | Current prompt against the older delivered answer | `prompt_final_reply_prev2_similarity` |
| S(D,F₂) | Current draft against the older delivered answer | `draft_final_reply_prev2_similarity` |
| S(P₁,F₂) | Previous prompt against the older delivered answer | `prompt_prev1_final_reply_prev2_similarity` |
| S(P₂,F₁) | Older prompt against the previous delivered answer | `prompt_prev2_final_reply_prev1_similarity` |
| J | Clipped prompt return | `prompt_return_after_reply_score` |
| W | Shared tokens divided by all distinct tokens | `token_overlap` |
| K, V, L | Peak match, mean prompt coverage, mean draft density | `sentence_alignment_{contact,coverage,density}_score` |
| O, M, E | Prompt similarity to successive sampled blocks | `prompt_original_reply_{opening,middle,ending}_continuity` |

Replace N with the same index throughout each input name. See
[SIGNALS.md](SIGNALS.md) for sampling and [metrics.py](../echo_collapse/metrics.py)
for the calculations. Raw cosines lie in [−1, 1]. Sentence and block
similarities are clipped to [0, 1]. Token overlap has a different scale
and meaning from cosine similarity. Subtracting one from the other would
lack a common unit of interpretation.

**History matters.** Fᵢ is the reply delivered to the user. Hᵢ is the
available reference for draft comparisons. The console uses earlier drafts.
The gateway seeds history from supplied assistant messages. The continuous
controller leaves unknown drafts missing. Mentioning an earlier answer
the user saw requires Fᵢ. Only substitute Hᵢ when its identity with Fᵢ is
known. Missing turns retain their place.

## How the 14 comparisons use their references

Use Xᵢ = S(P,Fᵢ) and Yᵢ = S(D,Fᵢ). The four historical draft
similarities Bᵢ and Rᵢ remain visible in inputs for inspection alone. A retained difference has a neutral midpoint of zero.
Larger positive values favor the first operand and larger negative values
favor the second. The magnitude tells how far apart the operands are.

### Which exchange does the draft resemble?

| Expression | Entries | Decision and meaning | Limit |
|---|---:|---|---|
| Tᵢ − C | 2 | **Keep.** Hold the draft fixed and change the prompt. Positive values favor the older request. | Related requests can both fit the draft. |
| Xᵢ − C | 2 | **Keep.** Hold the prompt fixed and change the answer reference. Positive values favor the earlier reference. | A follow-up can quote an earlier answer while asking for new information. |
| Yᵢ − Uᵢ | 2 | **Keep.** Compare recurrence over the same interval. Positive values mean the draft resembles the delivered reply more than the prompts resemble each other. | A repeated format can raise similarity even when the substance changes. |

The first two comparisons answer different questions despite sharing C.
For example, T₁ = 0.81, X₁ = 0.30 and C = 0.42 give +0.39 and −0.12.
The draft is closer to the earlier prompt, yet the current prompt is
closer to the new draft than to the earlier delivered answer. Preserve both signs.
Averaging would hide which pairing changed.

### What happened before the current draft?

| Expression | Entries | Decision and meaning | Limit |
|---|---:|---|---|
| R₁₂ − U₁₂ | 1 | **Keep as context.** Compare recurrence across the last two completed exchanges using delivered answers. | It stays fixed when the current draft changes. |
| A₁ − A₂ | 1 | **Keep as context.** Measure the change in prompt–reply contact across completed exchanges. | The tasks may differ in how much vocabulary or meaning an answer should share. |
| C − A₁ | 1 | **Keep.** Compare contact in the draft with contact in the latest completed exchange. | A precise short answer can have lower similarity than a long explanation. |
| J | 1 | **Replace the one-sided reading** with signed prompt return below. Preserve the paper input for reproducibility. | A clipped zero merges equality with greater similarity to the reply. |

The two contact differences form a sequence. Their sum is C − A₂.
Recording that sum as a third independent observation would duplicate
the same change. Historical values must never decide between two drafts
on their own. The [historical design review](SEMANTIC_INVENTORY.md#6-change-in-contact-across-exchanges)
explains the six [historical readings](#contact-and-direction-across-exchanges).

**Signed prompt return.** Does the current prompt resemble the
previous request or the delivered answer more? Use `U₁ − S(P,F₁)` in [−2, 2].
The current prompt stays fixed. A positive value favors the previous prompt,
a negative value favors the answer, and zero means equal similarity. With
U₁ = 0.60, answer similarities 0.60 and 0.85 both give J = 0 under the
usual delivered-reply calculation. The signed results are 0 and −0.25.
Neither direction establishes that the user is correcting the assistant.

The live J calculation clips the difference to [0, 1] and can use a fallback
reference as described in [SIGNALS.md](SIGNALS.md). The signed result cannot
be reconstructed from J alone. The signed comparison uses the previous delivered vector
directly. A missing vector gives `null`, even when a draft is available.

### How evenly does the draft engage with the request?

For each sampled prompt unit, find its strongest match anywhere in the
sampled draft. V averages these matches. Reverse the search to obtain L.
K is the strongest match anywhere in the matrix. Equal weighting describes
the sampled units without assuming which requirement matters most.

| Expression | Entries | Decision and meaning | Limit |
|---|---:|---|---|
| K − V | 1 | **Keep** for two or more prompt units. This is the mean shortfall of each prompt unit’s best match from the peak. | A large gap cannot identify an omitted requirement. An example or preamble can have weak contact. |
| K − L | 1 | **Revise availability.** Use two or more draft units. This is the mean shortfall of each draft unit’s best match from the peak. | Extra explanation, caveats or code can be useful despite low contact. |

Both gaps are nonnegative. With n units on the averaged side, at least
one best match equals K, so the gap is at most `K × (1 − 1/n)`.
An intermediate gap can reflect a single weak unit or several moderately
weak ones. A zero can mean uniformly strong or uniformly weak contact.
Preserve K and sample counts when comparing replies of different lengths.

For two prompt units with best matches 1 and 0 against a single draft
unit, K = 1, V = 0.5 and L = 1. Coverage gap is 0.5. Density gap is
mechanically zero in version 3. The current profile reports it as unavailable
because one draft unit cannot reveal variation. The sampled counts are
available in `profile.sample_counts`.

### How does contact change within the draft?

O, M and E use the same sampled prompt and different draft blocks. They
measure changes in topical proximity. A switch from introduction to worked
example can lower proximity while improving the answer.

| Expression | Entries | Decision and meaning | Limit |
|---|---:|---|---|
| O − M | 1 | **Keep.** Positive values indicate lower contact in the second block. | For a short reply this block may already contain the conclusion. |
| M − E | 1 | **Keep.** Negative values indicate rising contact from middle to ending. | Recovery also requires an earlier decline. |
| O − E | 1 | **Derive on demand** as (O − M) + (M − E) when all blocks exist. | A net zero can hide a dip. With only the endpoints available, compare them directly and leave the path unknown. |

Block differences range from −1 to 1. Keep the adjacent values separate.
Consider two drafts with the same opening.

| O, M, E | O − M | M − E | O − E | Opening weighted decline |
|---|---:|---:|---:|---:|
| 0.75, 0.25, 0.75 | +0.50 | −0.50 | 0 | 0.1875 |
| 0.75, 0.50, 0.50 | +0.25 | 0 | +0.25 | 0.1875 |

The alternative `O × max(0, O − (M + E)/2)` weights a fall by opening
strength. It gives both drafts the same score because averaging erases
the order of the later blocks. **Reject it as a replacement** for the
directional pair. An absent block supplies no evidence of a decline.

The [three trajectory readings](#contact-across-a-draft) summarize these
observations. The adjacent differences remain available separately.

### Which readings need no further calculation?

| Expression | Entries | Decision and meaning | Limit |
|---|---:|---|---|
| C | 1 | **Keep as an input.** Higher cosine means greater overall semantic proximity. | The draft can echo the request without answering it. |
| W | 1 | **Keep as an input.** Zero means no shared tokens for nonempty sets. One means identical token sets. | A paraphrase may share little wording. Negation can reverse a claim while preserving nearly all tokens. |

The current profile keeps both readings in `profile.inputs`.
Reprinting them in a comparison list creates no additional evidence.

## Experimental interactions

These hypotheses ask whether combining measurements gives a more useful ordering
of examples than its components. The [original study](FACTOR_FINDINGS.md)
did not validate these interactions. Keep their operands visible and test
each against the simpler comparison before adopting it.

### Contact across a draft

Use the three [sampled regions](SIGNALS.md#embedding-comparisons) of
one draft against the same prompt. These readings work on a first turn.
They reuse the existing vectors. See the [five semantic interpretations
and worked examples](SEMANTIC_INVENTORY.md#five-readings-of-contact-within-a-draft).

| Interaction key | Meaning | Range |
|---|---|---|
| `minimum_contact` | Lowest contact across the three regions. One weak region limits it. | 0 to 1 |
| `two_step_trend` | Positive for two successive declines, negative for two successive increases. | −0.5 to 0.5 |
| `middle_reversal` | Positive for contact regained after a dip, negative for a middle peak. | −1 to 1 |

Both signed readings use the smaller absolute step. If either step is flat,
both are zero. If any region is absent, all three readings are `null`.
With the current sampling rules, a prompt needs at least one qualifying
unit and the reply needs at least five. Missing data cannot establish a
flat trajectory or an improvement after a redraft.

### Coverage and density together

Consider a request for installation instructions and a price. A reply
can stay focused on installation and omit the price. A different reply
can address both and add unrelated paragraphs. A single average of
coverage and density can give both replies the same score.

Use the same sampled sentence matches for both directions. K is the
strongest match, V is mean request coverage and L is mean reply density.
All three are bounded between zero and one. Read the two values together.

| Question | Profile key | Calculation |
|---|---|---|
| How uneven is coverage when the draft stays close to the request? | `density_weighted_coverage_gap` | `L × max(0, K − V)` |
| How uneven is density when the draft covers the request broadly? | `coverage_weighted_density_gap` | `V × max(0, K − L)` |

Subtracting the mean from the peak measures the average shortfall on
one side. Multiplying by the opposite mean gives more weight to cases
where contact on that other side remains strong. At a fixed coverage
gap, halving density halves the first score. The reverse applies to the
second. The maximum with zero guards against rounding error because the
mean cannot exceed the peak. Neither calculation needs a decision threshold.

| Controlled matches | K | V | L | Request gap weighted by density | Reply gap weighted by coverage |
|---|---:|---:|---:|---:|---:|
| Both reply units match only the same one of two request units | 1 | 0.5 | 1 | 0.5 | 0 |
| Both request units match only the same one of two reply units | 1 | 1 | 0.5 | 0 | 0.5 |
| One matching pair and an unmatched unit on each side | 1 | 0.5 | 0.5 | 0.25 | 0.25 |
| Every unit has a perfect match | 1 | 1 | 1 | 0 | 0 |
| No units match | 0 | 0 | 0 | 0 | 0 |

The first score requires at least two sampled prompt units and one
reply unit. The second requires at least two reply units and one prompt
unit. A single unit on the weighting side makes that weight equal to K.
Missing samples or operands yield `null` for the affected direction.
Compare like sample counts. Longer drafts offer more opportunities
for a strong match.

**Limits.** The two products share the same evidence. Their difference
simplifies to `K × (L − V)` for valid operands. Collapsing them to that
difference loses the distinction between two moderate gaps and two zeros.
Always inspect K, V and L. A low pair can reflect weak contact throughout.
A background sentence can legitimately go unanswered and extra detail can
be essential. Neither product establishes a defect.

Compare the first product with the raw coverage gap and the whole-text
weighting below. Compare the second with the raw density gap. Hold review
volume and sample counts comparable. Retain a product for decisions only
if it helps identify the intended pattern on independent conversations.

### Does uneven coverage occur inside a closely related reply?

**Weighted coverage gap** (`weighted_coverage_gap`). For a multi-unit prompt use `clip(C) × K × (K − V)`,
where `clip(x) = min(1, max(0, x))`. The gap measures unevenness. K gives
more weight to a strong local match. Clipped C emphasizes drafts that
also resemble the request as a whole. Clipping discards negative direction,
so retain the original signed C. All factors are bounded and nonnegative.

| K | V | C | Gap | K × gap | Full product |
|---:|---:|---:|---:|---:|---:|
| 0.85 | 0.60 | 0.80 | 0.25 | 0.2125 | 0.17000 |
| 0.45 | 0.20 | 0.30 | 0.25 | 0.1125 | 0.03375 |

Higher scores emphasize selective contact within an otherwise related
draft. A middle score has several possible explanations. A low score
can arise from uniformly poor contact. K already constrains the gap, so
multiplying by K may overweight one strong match. Compare all three
columns on the same examples and retain the simplest useful expression.

### When the request recurs, does the answer recur too?

**Recurrence with weak contact** (`recurrence_with_weak_contact`). Compare the pair `(U₁, S(D,F₁))` alongside `(A₁, C)`.
The first pair shows whether both texts recur. The second shows how closely
each answer matches its own request. This separates repeated answers to
similar prompts from repeated answers after a change of topic.

The experimental summary for joint recurrence with weak contact is

```text
clip(U₁) × clip(S(D,F₁)) × (1 − clip(A₁)) × (1 − clip(C))
```

The recurrence factors require both prompts and both answers to resemble
their counterparts for a large product. The complements reduce the score
when either exchange has strong contact. Each complement measures a lack
of positive cosine similarity. It cannot establish a lack of understanding.
With both recurrences at 0.8, two contact values of 0.2 yield 0.4096.
Raising current contact to 0.8 lowers the result to 0.1024. A zero can
arise from any single zero factor. A repeated short answer can be correct.

### Recurrence with prompt return

The previous product can rise in a continuing exchange where the user
is following up on the answer. To examine that distinction, keep the
same three answer and contact factors. Replace the prompt recurrence
factor with the amount by which the current prompt favors the previous
request over the delivered answer, considering positive similarities only.

For the next three readings let X = S(P,F₁) and Y = S(D,F₁). The user
received F₁. A hidden draft cannot supply X or Y. Write c for clipping
to [0, 1] and [x]+ for max(0, x).

```text
recurrence_with_prompt_return =
    [c(U₁) − c(X)]+ × c(Y) × (1 − c(A₁)) × (1 − c(C))
```

The existing signed component U₁ − X remains visible in full. Clipping
the operands before taking the positive part prevents a negative
similarity to the last answer from amplifying prompt recurrence.
Replacing U₁ avoids weighting it twice. The variant never exceeds
`recurrence_with_weak_contact`. Compare the two as alternatives.

With U₁ and Y both 0.8 and A₁ and C both 0.2, the original score is
0.4096. X = 0.2 gives 0.3072 in the variant. X = 0.8 gives zero.
A follow-up may quote the previous answer to dispute it, so zero cannot
rule out correction. Neither reading establishes intent or inadequacy.

### Persistence across a change of request

Does the draft repeat the delivered answer while continuing to favor
the preceding request? Prompt movement and answer recurrence alone
can also describe shared boilerplate. Require a third property, closer
contact with the earlier request than with the current one.

```text
prior_request_persistence = (1 − c(U₁)) × c(Y) × [c(T₁) − c(C)]+
```

The first term grows as positive prompt similarity falls, the second measures
answer recurrence, and the last requires a positive match to the earlier
request that exceeds the clipped current match. When T₁ = −0.1 and
C = −0.8 the signed advantage is +0.7 but the product is zero.
For U₁ = 0.6, Y = 1, T₁ = 1 and C = 0.6 the product is 0.16. The same
repeated answer scores zero if both requests match it equally. Read Y
directly when repetition alone matters. A user can explicitly ask for
the same instructions in different words and produce a positive value.

### Movement alignment

Do the changes in the request and the answer point in similar directions?
Two similarity magnitudes tell us how far each text moved. They cannot
distinguish parallel from opposing movement. Use the dot product of the
two displacements in the same embedding space. Here p, d, p₁ and f₁
denote unit-length vectors. Expanding the product reuses four signed
cosines that EC already computes.

```text
prompt_answer_movement_alignment
    = (p − p₁) · (d − f₁) / 4
    = (C − T₁ + A₁ − X) / 4
```

Each displacement has length at most two. Dividing by four bounds the
result in [−1, 1] while preserving direction and magnitude. Positive
means the movements have a shared direction. Negative means they oppose
one another. Zero can mean perpendicular movement or no change on one
side. Small movements contribute little, even when parallel.

For a concrete check, use mutually perpendicular unit vectors a, b, c, d.
In every row below both prompt recurrence and answer recurrence are zero.

| Prompt change | Answer change | Alignment | Interpretation |
|---|---|---:|---|
| a → b | a → b | +0.50 | Same change |
| a → b | b → a | −0.50 | Opposite change |
| a → b | c → d | 0 | Perpendicular changes |
| a → b | a → c | +0.25 | Same departure, unrelated destinations |

The last row shows why a positive result cannot establish successful
adaptation. Inspect C and the two cross-turn pairings. The score carries
information about their joint geometry and shares their evidence.
It uses signed cosines without clipping. All three new readings use
the immediate previous exchange and return `null` for missing operands.

### Shared reference

How strongly do both current texts resemble the same earlier delivery?
Interaction version 6 computes each interval independently.

```text
shared_reference_prev1 = min(S(P,F₁), S(D,F₁))
shared_reference_prev2 = min(S(P,F₂), S(D,F₂))
```

Each reading ranges from −1 to 1. A negative value means at least one
similarity is negative. An unavailable operand leaves that interval
`null`. Requested repetition and a failure to advance can both yield
high shared reference. See the [worked example](SEMANTIC_INVENTORY.md#3-shared-reference-to-an-earlier-answer).

### Contact and direction across exchanges

Interaction version 5 adds six observations. Use A₂, A₁ and C in
chronological order. A₂ and A₁ describe delivered replies. C describes
the candidate draft. The [semantic inventory](SEMANTIC_INVENTORY.md#6-change-in-contact-across-exchanges)
gives the formulas, counterexamples and limits.

| Field | Interpretation |
|---|---|
| `historical_contact_trend` | Smaller of two successive losses, negative for two gains and zero for a flat step or reversal. |
| `recovered_contact` | Amount regained after a fall, capped at the prior loss. |
| `maximum_contact` | Strongest contact across all three pairs. Low values mean even that pair had little contact. |
| `previous_directional_agreement` | Cosine between changes in prompts and delivered answers across the two completed exchanges. |
| `current_directional_agreement` | Same cosine from the latest completed exchange to the current prompt and draft. |
| `directional_agreement_loss` | Previous minus current agreement. A positive value means the movements became less aligned. |

The first three require all three contact values. Each direction can be
measured independently. Its two displacements must have nonzero length
and the profile must use semantic embeddings. The loss requires both
directions. Exact repetition makes direction unavailable while recurrence
can still be measured. A shorter correct answer can also reduce agreement.
The diagnosis uses the three contact summaries and current direction
with corroborating evidence. Previous direction and direction loss stay
available for inspection.

### Alternatives to leave out

- Prompt movement times answer recurrence alone cannot distinguish a
  continued response to the earlier request from a generic repeated answer.
- A maximum over two earlier replies hides which reply the prompt and
  draft both resemble. Examine each interval separately and use the
  same reference for both comparisons. Never combine the strongest
  prompt match at one interval with the strongest draft match at another.
- A historical recurrence gap and the present recurrence gap can describe
  persistence across exchanges. A product that also assumes an earlier
  topic shift still matters now adds an unverified condition. Keep the
  time sequence until that condition has independent support.

## Validation before relying on the provisional rules

- Check the worked examples, reversed signs, ties, unavailable references
  and single-unit cases. Hold the text fixed and vary all prototype scores.
  The diagnostic values must remain identical.
- Compare a requested repetition with an unwanted repeat, a brief correct
  reply with an unrelated reply, and a recovered ending with a sustained
  decline. Record where the measurements cannot distinguish the cases.
- Have reviewers judge coverage and conversational progress independently
  of the scores. Compare candidate rankings at equal review volume on
  held-out conversations. Report missed cases, false alarms and missing
  measurements by sample count. Reject added complexity that gives no
  reproducible advantage over the simpler operands.
- Version any changed keys or missing-value rules. Keep older profiles
  readable. Evaluate thresholds separately after choosing the formulas.

### Evaluating sampled trajectories

Report total turns, eligible turns and the number of distinct conversations
in each split. Count short replies separately from absent stored embeddings.
Keep whole conversations together when separating development, calibration
and final evaluation. Reserve the final set before changing the formulas.

Reviewers should independently assess the sampled trajectory and whether
a change helped or hurt the answer. Include useful digressions, code,
legitimate caveats and repeated conclusions. Compare against the original
adjacent differences on the same turns. Report coverage, disagreements,
false alarms and misses by reply length, with uncertainty estimated across
conversations. If data are sparse for a pattern, collect more independent
examples before setting a threshold.

## Reading the running profile

The console, gateway turn engine and `ECController` use [the same profile](../echo_collapse/diagnostics.py).
The [continuous controller](../echo_collapse/continuous.py) returns it under
`before` and, for a changed and remeasured candidate, `after`.

| Version 5 field | Meaning |
|---|---|
| `inputs` | Available operands from the 21 eligible signals plus six delivered-reply similarities using existing embeddings. |
| `sample_counts` | Up to six sampled units per side under `prompt` and `reply`. Compare with `prompt_total` and `reply_total` before interpreting a gap. |
| `comparisons` | 14 differences keyed by input names joined by ` - `. Signed prompt return uses `prompt_similarity_prev1 - prompt_final_reply_prev1_similarity`. |
| `interactions` | Six products, signed movement alignment and three [trajectory readings](#contact-across-a-draft), two [shared reference readings](#shared-reference) and six [historical readings](#contact-and-direction-across-exchanges). A missing operand yields `null`. |
| `interaction_version` | Version 6 adds shared reference at both lags. Version 5 added six historical readings and two cross pairs. Version 4 added the three trajectory readings. Version 3 added persistence, return-sensitive recurrence and movement alignment. Version 2 added the two coverage–density products. Older version 4 profiles with no interaction version retain their original two products. |
| `missing` | Unavailable input names and unmet sampling requirements, including `two_prompt_units` and `two_reply_units`. |
| `status` | `measured` for complete inputs and sampling, `partial` for incomplete profiles with a comparison, `insufficient_evidence` when no comparison is available. |
| `defect_assessment` | Optional, independently versioned evidence for a possible defect. Older profiles without this field remain readable. |
| `version`, `adequacy` | Profile version 5. Gate version 5 consumes defect assessment version 4. Older cards retain their original estimates. |

**Reading older records.** Review cards preserve the profile that was
recorded. Version 4 used `original_reply_similarity_prevN` and
`reply_prompt_dependency_prevN` for four differences. Version 5 replaces
their left operands with `draft_final_reply_prevN_similarity` and
`prompt_final_reply_prevN_similarity`, respectively. Read the version
before comparing saved results. Version 5 also changes sampling, so
sentence and region values may differ even with unchanged formulas.
Version 3 has 17 entries under `comparisons`. From version 4 onward read
`cosine_user_reply`, `token_overlap` and `prompt_return_after_reply_score`
from `inputs`. Use `opening_to_end(profile)` from `echo_collapse.diagnostics`
for the net block difference. Never infer a negative signed return from a
clipped zero or backfill missing interaction values on older cards.

For [optional correction](ARCHITECTURE.md#3-optional-correction), compare
`changes`, `interaction_changes` and `defect_changes` separately. Each
requires both values. The model receives a single targeted instruction
when the gate selects a finding and the host enables reconsideration.

## Defect assessment

Read `profile.defect_assessment.diagnosis.findings` on a new measured
turn. Version 4 keys every qualifying finding by the corresponding
`magnitudes` entry. Each finding stores an observation, the contributing
interaction values and a potential target. A null target preserves a
concern with insufficient support for an edit. The final selection is
`profile.adequacy.target`. Empty findings and an unavailable diagnosis
are different. Hash embeddings or missing current contact yield a null
diagnosis. Older cards retain the findings and limits originally recorded.

The [implementation](../echo_collapse/defect_assessment.py) reports
`evidence`, `counterevidence` and `uncertainty`. Each observation names its
source, magnitude and meaning. A source identifies a calculation. EC
does not assign a defect type, probability or severity. Reusing a
measurement in several formulas gives no extra vote.

**Availability.** The nested `status` describes the available measurements.
`measured` requires coverage, complete comparisons at both lags, both
recurrence and persistence, and no truncation. `partial` includes first
turns with usable local measurements and longer texts with sampling.
`unavailable` means no usable observation, including missing current
contact or local hash embeddings. A measured zero stays visible.
An absent observation gives no evidence of success. Missing historical
fields on older cards remain absent.

| Source | Question and magnitude | Limit |
|---|---|---|
| `joint_contact_shortfall` | How far below full similarity are **both** whole-text and peak unit contact? Take the smaller shortfall, `1 − max(clip(C), K)`, in [0, 1]. | Full similarity can be an echo. A useful answer may be far from the request in wording or form. |
| `coverage_gap` | How unevenly do request units match? Use K − V in [0, 1] and check for an isolated loss in a focused draft. | A weakly matched unit may be background information. Uniformly weak contact gives zero gap. |
| `paired_margin` | At each lag i, compute a = Tᵢ − C and b = Xᵢ − C. If both favor the earlier pairings, report min(\|a\|, \|b\|) as evidence. If both favor current contact, report the same magnitude as counterevidence. Range [0, 2]. | A tie or opposing signs leave direction unresolved. Preserve conflicts across turns. A legitimate return to an earlier topic can favor the earlier prompt. |
| `prior_request_persistence` | How much does a repeating draft still favor an earlier request after a change? Reuse the [persistence product](#persistence-across-a-change-of-request) in [0, 1]. | This remains measurable if a paired comparison ties. The user can request repetition. |
| `recurrence_with_weak_contact` | How much do both sides recur while their mutual contact remains weak? Keep the base product for comparison. The return-sensitive variant has its own magnitude and shares this observation. | Neither product establishes that the user rejected an answer. |

For example, with current contact 0.40 and cross-turn matches 0.80 and
0.60, both favor earlier pairings by at least 0.20. The shared margin
is 0.20. If the second match falls to 0.30 the directions disagree.
No average should mask that disagreement.

### Additional assessment formulas

The underlying 14 differences and 18 interactions remain unchanged.
Assessment version 2 adds the following calculations. Read
`defect_assessment.magnitudes` by name. Missing operands leave the
corresponding key absent. A measured zero remains available for comparison.

| Question | Calculation | Meaning for reconsideration |
|---|---|---|
| Does one request unit stand apart? | `isolated_shortfall` = second-smallest best match minus smallest best match. Require at least two sampled request units. | A unique minimum locates a passage to inspect. A tie selects no passage. With two units this equals twice the coverage gap, so it adds location rather than independent evidence. |
| Is the ending outside both preceding contact levels? | `ending_margin` = median(O, M, E) − E. | Positive means the ending falls below both earlier blocks. Negative means it exceeds both. An ending between them scores zero. Check completion while preserving useful examples. |
| Is current contact outside both earlier exchanges? | `historical_margin` = median(A₂, A₁, C) − C. | A loss below both earlier values can reflect a task change. A gain above both is counterevidence. This works even when the first step was flat. |
| Does the reply persist more than the prompt while favoring that same earlier request? | `excess_persistence_prevN` = max(0, min(Yᵢ − Uᵢ, Yᵢ, Tᵢ − C, Tᵢ)). | The smaller common excess caps support. Requiring positive Yᵢ and Tᵢ excludes apparent advantages between negative matches. Keep the two lags separate. |
| Did the texts move in opposing directions while contact declined? | `opposed_contact_loss` = max(0, −movement alignment) × max(0, A₁ − C) / 2. | Opposing motion alone can be appropriate. The product also requires a fall in contact. The divisor is the full signed cosine span. |

The two endpoint margins equal the signed distance beyond the interval
formed by their first two values. Their ranges are [−1, 1] within a draft
and [−2, 2] across exchanges. The other three formulas range from 0 to 1.
`paired_margin_prevN` also preserves sign, positive for evidence favoring
earlier pairings and negative for counterevidence. The evidence lists
report absolute magnitudes with the direction expressed in words.

### Interaction roles

These are the 18 interaction formulas in version 6. The first 14 have
a demonstrated path to changing a finding. A guard can withhold support.
The last four have no diagnostic threshold. The 14 intermediate differences
are separate inputs. The [inventory](SEMANTIC_INVENTORY.md) gives examples
of successful answers that could produce similar signals.

| Interaction | Direction and joint role | Counterexample or limit |
|---|---|---|
| `density_weighted_coverage_gap` | Higher means more selective engagement in a focused reply. Require an isolated weak request unit and complete sampling. | Background information may need no answer. |
| `coverage_weighted_density_gap` | Higher means reply units vary in contact despite coverage. Require a weak, declining ending. | A necessary caveat can lower density. |
| `minimum_contact` | A low floor matters when the ending is the low point. | One weak middle passage can recover. |
| `two_step_trend` | Positive values measure a decline sustained across two steps. Require a low ending and density loss. | An example can move away from the wording of a question. |
| `middle_reversal` | A negative value can support a fall after a middle peak. A positive value describes recovery. | A final qualification can be useful. Treat decline and a peak as alternatives. |
| `prior_request_persistence` | Higher means reuse after a change with continued pull toward the previous request. Require excess persistence and a link to that request. | A requested rephrasing can look similar. |
| `shared_reference_prev1` | A strong common reference to the most recent delivery withholds the persistence finding for that exchange. | Following up on a prior answer can justify reuse. |
| `shared_reference_prev2` | Apply the same guard to the older exchange independently. | Matches to different deliveries cannot establish one common reference. |
| `recurrence_with_prompt_return` | Higher means both sides recur under weak contact and the request favors the previous question over the answer. | A useful repeated short answer can have low contact. |
| `prompt_answer_movement_alignment` | More negative values contribute to opposed contact loss when current contact also falls. | The magnitude depends on both step lengths. |
| `current_directional_agreement` | Require actual opposition, with both steps large enough to interpret. | An angle alone is unstable on small movements. |
| `historical_contact_trend` | Two losses support reconsideration when current whole and peak contact are low and the draft favors the last request. | A change of task or format can reduce contact. |
| `maximum_contact` | A low ceiling across three exchanges supports weak contact when the request returns. | Three valid brief answers can all score low. |
| `recovered_contact` | A material rebound withholds that three-exchange finding. | Recovery measures similarity, without certifying a fix. |
| `weighted_coverage_gap` | A larger gap weighted by whole-text and peak contact remains a benchmark. | It did not improve the earlier omission ranking over the raw gap. |
| `recurrence_with_weak_contact` | The broader recurrence product remains a benchmark for prompt return. | It cannot distinguish a follow-up as directly. Both products share most factors. |
| `previous_directional_agreement` | Historical context for the starting direction. | It is constant across revisions of this draft. |
| `directional_agreement_loss` | Larger means movement became less aligned. Keep for inspecting changes between transitions. | With fixed history this reverses the current direction ranking. Correct shortening also raised loss in controls. |

The [joint tests](../tests/test_interaction_diagnosis.py) exercise all 14
inputs in selected findings. Arithmetic coverage cannot establish
behavioral accuracy. See the [offline replay](SEMANTIC_AUDIT.md#interaction-diagnosis-replay).

**Locating uneven coverage.** The console and controller reuse the best
match already calculated for each sampled prompt unit. `unit_matches`
on the coverage observation contains one-based positions in the original
sequence of extracted units and clipped similarities. It stores no text.
Matches of 1.0 and 0.4 yield a peak of 1.0, mean of 0.7 and gap of 0.3.
The second unit warrants inspection if the gap matters. Its lower rank
alone cannot establish an omission.

**Evaluation.** Reusing the [controlled cases](SEMANTIC_AUDIT.md#behavioral-checks-after-the-revisions),
the omitted second request had the lower match in 23 of 24 BGE pairs and
24 of 24 MiniLM pairs. Every complete answer also had a lower match on
one side. Mean coverage gaps for complete and incomplete replies were
0.024 and 0.112 with BGE, 0.041 and 0.207 with MiniLM. Joint contact
shortfall increased on only 16 and 13 omissions respectively. It measures
a different relationship. These repeated probes supply no calibrated
threshold. Keep the human verdict independent of the gate.

## Automated adequacy

Read `profile.adequacy` on enabled turns and `before.adequacy` or
`after.adequacy` when using the continuous controller. Version 4 removes
`estimate` from new records. The gate consumes only the defect assessment.
Its sole decision is an optional `target`. It never assigns answer quality.

| Console display | Gate output | Implication |
|---|---|---|
| Reconsideration warranted | `target` names a source and, where relevant, a prior exchange | An opted-in host can request one targeted edit. |
| No intervention | Null `target` and empty `uncertainty` | No finding warrants a call. |
| Abstained | Null `target` with reasons in `uncertainty` | The evidence is missing, ambiguous or conflicting. |

The last two outcomes both leave the draft alone. Neither certifies the
answer. The `supporting` and `contrary` lists explain the relationships
behind the decision. A candidate is measured once and never triggers
another correction. Older review cards keep their stored estimates.

### Decision rule

[Diagnosis version 4](../echo_collapse/defect_assessment.py) uses provisional
engineering thresholds. The original paper supplied no cutoffs. Keep their
scales separate. For example, 0.12 on a weighted gap can result from a
0.20 shortfall at weight 0.60. The opposition product divides by two,
so 0.10 opposition with 0.20 lost contact gives 0.01. These are reference
points for testing, pending independent calibration. A tolerance of
10⁻¹² protects computed differences at the boundary from rounding.

The [version 5 gate](../echo_collapse/adequacy.py) considers these sources
in table order. It prefers local evidence that can identify where to edit.
Within a source the larger margin wins, with ties going to the more recent
exchange. Keep every finding available for comparative review. Use
Xᵢ = S(P,Fᵢ) and Yᵢ = S(D,Fᵢ) with the [profile notation](#how-to-read-an-exchange).

| Eligible source | Evidence required for one possible edit |
|---|---|
| `coverage_gap` | K − V ≥ 0.20, or at least two reply units with L × (K − V) ≥ 0.12 and isolated shortfall ≥ 0.20. Require at least two request units and complete matches across both sides. An incomplete raw gap remains a concern only. |
| `ending_margin` | Complete sampling with at least five reply units. Ending margin ≥ 0.10, minimum contact < 0.30 and V × (K − L) ≥ 0.12. Require trend ≥ 0.10 or reversal ≤ −0.10. |
| `paired_margin` | Tᵢ − C and Xᵢ − C both exceed 0.05 at the same interval. |
| `excess_persistence` | Excess ≥ 0.20, Yᵢ ≥ 0.60 and shared reference < 0.60. Require Uᵢ ≥ 0.30 and Uᵢ − Xᵢ ≥ 0.10 so there is evidence of a continuing task. At lag one also require the change-weighted persistence product ≥ 0.10. |
| `recurrence_with_prompt_return` | Return-sensitive recurrence ≥ 0.25 with U₁ and Y₁ each ≥ 0.60, A₁ and C each < 0.30. |
| `opposed_contact_loss` | Product ≥ 0.01, current directional agreement ≤ −0.25, C < 0.30 and both U₁ and Y₁ ≤ 0.95. |
| `historical_margin` | Two successive contact losses each ≥ 0.10, C and K each < 0.30 and T₁ − C > 0.05. |
| `joint_contact_shortfall` | C and K each < 0.20. Prefer the strongest reference Xᵢ − C > 0.05. Otherwise require maximum contact < 0.20, recovery < 0.10, U₁ ≥ 0.60 and U₁ − X₁ ≥ 0.20. Without corroboration preserve the weak-contact concern alone. |

**Abstention and conflict.** Missing operands leave the affected test
unresolved. A near copy of the prompt or either delivery (similarity ≥ 0.98)
blocks any edit. A qualifying local finding can survive favorable topic
comparisons. A historical edit is ambiguous if Yᵢ ≥ 0.60 and excess
persistence ≥ 0.20 but Uᵢ and Xᵢ are both below 0.30. A request to transform
a previous answer can have that pattern. See `history_limits`.

Either signed cross-turn difference below −0.05 favors the current pairing.
For persistence and recurrence check that conflict at the **same** interval.
Beating an unrelated earlier answer does not resolve repetition. Other
historical findings abstain on conflicting directions across either lag.
If both comparisons favor current contact at a lag, the gate can report
no intervention. It records uncertainty if C is still below 0.30.

For example, current similarity 0.65 against alternatives 0.30 and 0.40
gives −0.35 and −0.25. Both support topic fit. If the two request units
match at 1.0 and 0.2, the coverage gap is 1.0 − 0.6 = 0.4. With complete
sampling, the gate retains both supporting comparisons and selects
`coverage_gap`. The model may keep the draft unchanged if it already
satisfies the request.

The [controlled rerun](SEMANTIC_AUDIT.md#diagnosis-and-adequacy-version-3)
shows how the same numerical cutoff behaves differently across embedding
models. Evaluate independently before relying on the provisional decision.

## Comparative adequacy

After one changed and successfully remeasured candidate, the controller
returns `review["comparative_adequacy"]`. Otherwise the field is `None`.
[Version 2](../echo_collapse/comparative.py) uses an exploratory 0.05
tolerance for changes, separate from the thresholds for diagnosing a
single draft. The tolerance requires calibration. The comparison uses
only the two profiles and makes no provider calls.

**Repair.** Hold the original target and prior exchange fixed. Given its
original and revised magnitudes B and A, compute
`reduction = max(0, B) − max(0, A)`. A paired margin that changes from
0.30 to −0.20 earns 0.30 of reduction. Crossing to the other side
supplies no extra credit. Require reduction greater than 0.05, except
for the smaller opposition product, which must fall by more than 0.005.
The product still needs a material contact gain.

- For coverage, also require a gain greater than 0.05 in average coverage
  and in every original weakest unit’s best match. Weakest positions are
  fixed before reviewing the revision. Lowering the strongest match alone
  can shrink the gap without repairing an omission.
- For an ending, require increases greater than 0.05 in both ending
  contact and density. Weakening the opening cannot establish a repair.
- For each historical target, require an increase in current
  request–draft similarity greater than 0.05 and a final value of at least
  0.30. This prevents a gain based only on losing contact with the older
  request or matching a single sentence.

**Preservation and regression.** Record revised minus original values for
whole-text contact, coverage and density in `changes`. Compare best reply
matches at the same request positions in `unit_changes` for multi-unit
requests. Record losses exceeding 0.05 in `regressions`. Any such loss
blocks replacement. Gains elsewhere cannot cancel it.

**New and remaining concerns.** Compare all keys in `diagnosis.findings`,
including concerns without an eligible edit and findings hidden by target
selection. Given original and revised sets B and A, `introduced` is A minus
B and `remaining` is their intersection. Either set blocks replacement.
An empty candidate intervention target alone cannot show that the original
issue cleared. A conflict can also suppress target selection.

**Availability.** Require semantic measurements, complete sampling,
comparable request positions and the same original target. Treat a
missing previously measured paired or ending margin, or a near-copy
warning, as inconclusive. Both diagnoses need the findings field and
the candidate must retain every interaction used in the original findings.
No value is imputed for a lost measurement.

| Status | Meaning |
|---|---|
| `inconclusive` | See `limits` for missing evidence or a near copy. Retain the original. |
| `not_improved` | See `reasons` for failed repair, regression or outstanding concerns. Retain the original. |
| `improved` | The measured relationships passed. The revision is eligible for host acceptance. |

**Example.** Request-unit matches (0.90, 0.20) become (0.90, 0.80).
Coverage rises from 0.55 to 0.85. The gap falls from 0.35 to 0.05.
Reduction is 0.30 and the weakest match gains 0.60. A density change
from 0.80 to 0.78 is within tolerance. With other evidence stable and no
new concern, the revision passes. Matches of (0.20, 0.20) would close
the gap completely while losing the first requirement and failing the
comparison. Neither calculation verifies the truth of an answer.
