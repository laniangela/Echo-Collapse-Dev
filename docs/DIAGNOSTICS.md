# Continuous diagnostics

A diagnostic profile describes relationships between the current prompt,
the draft and earlier exchanges. Each value answers a specific question.
Several relationships can matter at once. Their interpretation depends on
what the user asked for.

## Example

Suppose a draft has cosine similarity 0.81 to the previous request and
0.42 to the current request. The draft resembles the prior draft at 0.87,
while the two requests resemble each other at 0.36.

| Calculation | Result | Observation |
| --- | ---: | --- |
| 0.81 − 0.42 | +0.39 | The draft is closer to the previous request. |
| 0.87 − 0.36 | +0.51 | The drafts are more similar to one another than the prompts are. |

A reviewer or model can use both observations together. If the previous
answer was “Open Settings,” repeating that answer may be helpful after
“Can you repeat the first step?” It may leave “Settings is open. Which
menu next?” unanswered. The numbers alone cannot settle the question.

## Reading the profile

The [signal reference](SIGNALS.md) defines the operands and their sampling.
The [continuous controller](../echo_collapse/continuous.py) exposes a flat
profile under `before` and, for a changed and measured candidate, `after`.
Each comparison key is the signal name or an ordered expression such as
`original_reply_similarity_prev1 - prompt_similarity_prev1`. The host can
inspect these values without selecting a category.

The console, gateway turn engine and `ECController` use the same
[version 3 formulas](../echo_collapse/diagnostics.py) under `profile`.
The short labels below describe the calculations. The API keys use the
full operands in the order shown.

For signed differences, a positive value means the first operand is larger.
Zero means equality. Differences of signed cosines range from −2 to 2.
Magnitude alone establishes neither statistical significance nor the
probability of an error.

### Across turns

Substitute 1 and 2 separately for `N` in each formula. These suffixes
identify the one-turn and two-turn intervals. Opposite signs can reveal a return to
an earlier topic that averaging would obscure.

| Question | Formula |
| --- | --- |
| Which request does the draft resemble more? | `original_reply_continuity_with_prompt_prevN` − `cosine_user_reply` |
| How does repetition of answers compare with repetition of requests? | `original_reply_similarity_prevN` − `prompt_similarity_prevN` |
| Does the current prompt resemble a prior answer more than the current draft? | `reply_prompt_dependency_prevN` − `cosine_user_reply` |

### Across completed exchanges and the current draft

| Field | Formula | Interpretation |
| --- | --- | --- |
| `previous_recurrence_gap` | `final_reply_recurrence_between_prev1_prev2` − `prompt_recurrence_between_prev1_prev2` | A positive value means the last two delivered answers resembled one another more than their prompts did. |
| `previous_contact_change` | `prompt_prev1_final_reply_prev1_continuity` − `prompt_prev2_final_reply_prev2_continuity` | Positive means prompt–answer similarity rose between completed exchanges. |
| `draft_contact_change` | `cosine_user_reply` − `prompt_prev1_final_reply_prev1_continuity` | Compare the current draft with the most recent completed exchange. A revision may change this value. |
| `prompt_return` | `prompt_return_after_reply_score` | The signal already measures relative return to the previous prompt. Clipping hides negative differences. |

### Within the draft

| Field | Formula | Interpretation |
| --- | --- | --- |
| `coverage_gap` | `sentence_alignment_contact_score` − `sentence_alignment_coverage_score` | How far the strongest match exceeds average coverage across prompt units. Requires at least two prompt units. |
| `density_gap` | `sentence_alignment_contact_score` − `sentence_alignment_density_score` | How far the strongest match exceeds average contact across draft units. |
| `opening_to_middle` | `prompt_original_reply_opening_continuity` − `prompt_original_reply_middle_continuity` | Positive means contact declined in the middle. |
| `middle_to_end` | `prompt_original_reply_middle_continuity` − `prompt_original_reply_ending_continuity` | Negative means contact recovered toward the end. |
| `opening_to_end` | `prompt_original_reply_opening_continuity` − `prompt_original_reply_ending_continuity` | Net decline across the sampled reply. |

Sentence gaps range from 0 to 1. Regional differences range from −1 to 1.
For regional values 0.75, 0.25 and 0.75, the two segments yield +0.50 and
−0.50. The overall difference is zero. It equals the sum of the segments,
so counting all three as independent observations would duplicate evidence.

### Whole-turn measurements

The profile also reports `semantic_contact` from `cosine_user_reply` and
`token_overlap` directly. These measure semantic proximity and shared
vocabulary on different scales. Either can be high when the draft disputes
the user's claim.

## Missing values and interpretation

Each API entry records `inputs`, `comparisons`, `missing`, `status` and
`version`. An unavailable comparison is `null`. A missing ending still
allows the opening-to-middle comparison. The status describes availability
only. It is `measured` when all comparisons are available, `partial` when
some are available and `insufficient_evidence` when none are available.

Check absolute values alongside differences. A large gap can arise even
when both texts have low similarity. Preserve the interval, operands and
missing values when presenting the evidence for [optional correction](ARCHITECTURE.md#3-optional-correction).
No automatic trigger, aggregate score or acceptance cutoff has been selected.

## Automated adequacy

Read `profile.adequacy` on enabled turns and `before.adequacy` or
`after.adequacy` when using the continuous controller. Version 1 estimates
conversational fit as `likely_adequate`, `likely_inadequate` or `uncertain`.
The estimate is provisional. EC makes no extra model call, changes no reply
and leaves the human response verdict blank.

Each supporting or contrary observation includes the comparison key, signed
value and an explanation. The parent profile preserves the operands and
missing values. The uncertainty list explains why EC withheld a direction.
An empty list carries no statistical confidence guarantee.

### Decision rule

The [initial constants](../echo_collapse/adequacy.py) are engineering
hypotheses awaiting calibration. The paper did not establish them.

1. At each of the two prior turns, compare current request–draft similarity
   with two alternatives. Pair the draft with the older request and the
   request with the older original draft. Each gap is alternative minus
   current. Below −0.05 supports current fit, above +0.05 raises concern.
   Smaller differences and missing comparisons supply no direction.
2. Require both gaps at one interval to point the same way. A supporting
   estimate also requires current similarity of at least 0.30.
3. An unrelated answer can match neither request. If current similarity and
   the strongest sampled sentence match are both below 0.20, record weak
   contact. This can support `likely_inadequate` when the current request
   matches an older draft more closely by over 0.05, even if the first gap
   is inconclusive. Unsampled sentences cannot satisfy this condition.
4. For multiple request units, a strongest-match minus coverage gap of
   at least 0.20 adds contrary evidence. It cannot settle adequacy alone.
5. Return `uncertain` for conflicting evidence, an inconclusive comparison,
   missing current similarity, or similarity of at least 0.98 to the request
   or a prior original draft. Repetition can be appropriate. First turns
   lack a reference exchange. Local hash vectors always cause abstention.

For example, current similarity 0.65 against alternatives 0.30 and 0.40
gives −0.35 and −0.25. With no counterevidence or ambiguity, EC estimates
`likely_adequate`. A coverage gap of 0.40 changes that to `uncertain`.
The comparisons share operands and never count as independent votes.

Only the relevant subset of the 21 eligible measurements enters this rule.
The other comparisons remain visible. Hosts must use compatible semantic
vectors across turns. Topic similarity can miss incorrect facts, omitted
requirements, or a change in intent. Evaluate on independent conversations
using the [validation plan](ARCHITECTURE.md#validate-adequacy-independently).
