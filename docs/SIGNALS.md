# Signal definitions and semantic meanings

EC exposes 34 measurements. This reference defines the values available
to the engine. [Continuous diagnostics](DIAGNOSTICS.md) describes how EC
compares them across turns and within a reply.

## Measurement and diagnostic inputs

The measurement layer includes direct similarities, token overlap and
summaries such as sentence coverage. Some signals already express a
difference. For example, prompt return is a clipped difference between
two similarities. The diagnostic layer can report it directly. Other
relationships require a calculation, such as subtracting coverage from
the strongest sentence match. A derived value shares evidence with its
operands.

| Class | Count | Role |
| --- | ---: | --- |
| Conversation-derived | 21 | Eligible for comparisons that match the meaning of the measurement |
| Prototype-dependent | 13 | Visible for inspection, excluded from continuous diagnostics |

The API groups measurements by source. The 25 paper inputs span both
classes. All nine embedding comparisons are conversation-derived. Several
measurements share operands. Counting each as independent evidence would
overstate support. Only conversation-derived inputs enter the continuous profile.

Profile 5 records up to 27 inputs. Six
additional similarities use delivered replies from existing embeddings.

| Profile-only input | Comparison |
|---|---|
| `prompt_final_reply_prev1_similarity` | S(P,F1) |
| `draft_final_reply_prev1_similarity` | S(D,F1) |
| `prompt_final_reply_prev2_similarity` | S(P,F2) |
| `draft_final_reply_prev2_similarity` | S(D,F2) |
| `prompt_prev1_final_reply_prev2_similarity` | S(P1,F2) |
| `prompt_prev2_final_reply_prev1_similarity` | S(P2,F1) |

All six require the actual delivery. Zero vectors, unequal dimensions
and mixed hash and semantic pairs leave a comparison unavailable.
The paper and embedding signal exports remain at 25 and nine fields.

## Reading the formulas

- `P` is the current user prompt and `D` the original draft before correction.
  Suffixes 1 and 2 mean one and two turns back. `P1` is the previous prompt,
  `D1` its draft and `F1` the reply actually delivered. Here `F1` denotes
  a reply, unrelated to the [paper’s factor labels](FACTOR_FINDINGS.md).
- `S(x,y)` is cosine similarity between embeddings in the same model space,
  the dot product divided by the product of vector lengths. Its range is
  −1 to 1. `clip(x)` bounds a number to [0, 1].
- `H1` and `H2` are the draft references one and two turns back. The
  console uses earlier draft vectors. The gateway seeds its references
  from supplied assistant messages. In `ContinuousController`, unknown
  earlier drafts remain unavailable. No category masks a history slot.
  `B1` is the separate previous-reply vector used by the prompt-return
  calculation. The console uses the final vector when available and falls
  back to the draft for that calculation. The profile marks prompt
  return unavailable when the prior pair is absent or the delivered vector
  is explicitly missing. A measured zero means the prompt resembles the
  previous reply at least as much as it resembles the previous prompt.
- A high similarity means two texts occupy nearby positions in the embedding
  space. It cannot establish truth, agreement, intent or task completion.
  A reply can dispute a claim using almost the same words.

The source of truth for keys and calculations is
[metrics.py](../echo_collapse/metrics.py). [turn_engine.py](../echo_collapse/turn_engine.py)
selects the inputs, constructs batches and carries state through the caller.

## Eligible measurements from the paper

| Signal | Calculation | Semantic interpretation |
| --- | --- | --- |
| `cosine_user_reply` | `S(P,D)` | Overall semantic contact between the current request and draft. |
| `prompt_similarity_prev1` | `S(P,P1)` | Persistence of the immediately preceding user request or topic. |
| `prompt_similarity_prev2` | `S(P,P2)` | Return to an earlier user request or topic. |
| `prompt_return_after_reply_score` | `clip(S(P,P1) − S(P,B1))` | How much the user returns to the prior prompt relative to taking up the reply. A derived contrast. |
| `original_reply_similarity_prev1` | `S(D,H1)` | Similarity to the previous draft, for inspection. |
| `original_reply_similarity_prev2` | `S(D,H2)` | Similarity to the older draft, for inspection. |
| `reply_prompt_dependency_prev1` | `S(P,H1)` | Current prompt similarity to the prior draft, for inspection. |
| `reply_prompt_dependency_prev2` | `S(P,H2)` | Current prompt similarity to the older draft, for inspection. |
| `token_overlap` | Set intersection size divided by union size for lowercase word tokens in P and D. | Shared vocabulary. No predefined word list. |
| `sentence_alignment_contact_score` | Largest entry in the sentence comparison matrix. | Strongest local connection between any prompt unit and draft unit. |
| `sentence_alignment_coverage_score` | Mean of the maximum in each prompt row. | Breadth of engagement across the sampled prompt units. |
| `sentence_alignment_density_score` | Mean of the maximum in each draft column. | How consistently draft units stay close to some part of the prompt. |

For the matrix, each row is a prompt unit and each column a draft unit.
Entry `i,j` is `clip(S(prompt unit i, draft unit j))`. One strong match can
give high contact despite low coverage. A single prompt unit makes contact
and coverage equal by construction.

## Embedding comparisons

| Signal | Calculation | Semantic interpretation |
| --- | --- | --- |
| `original_reply_continuity_with_prompt_prev1` | `S(D,P1)` | Whether the draft continues the previous request. |
| `original_reply_continuity_with_prompt_prev2` | `S(D,P2)` | Whether the draft continues a request from two turns back. |
| `prompt_recurrence_between_prev1_prev2` | `S(P1,P2)` | How stable the user's topic was before the current prompt. |
| `final_reply_recurrence_between_prev1_prev2` | `S(F1,F2)` | How much the two preceding delivered replies resembled each other. |
| `prompt_prev1_final_reply_prev1_continuity` | `S(P1,F1)` | Contact between the previous request and the answer the user received. |
| `prompt_prev2_final_reply_prev2_continuity` | `S(P2,F2)` | The same comparison two turns back. |
| `prompt_original_reply_opening_continuity` | `clip(S(Q,Ropen))` | Prompt contact at the start of the draft. |
| `prompt_original_reply_middle_continuity` | `clip(S(Q,Rmid))` | Prompt contact through the sampled middle. |
| `prompt_original_reply_ending_continuity` | `clip(S(Q,Rend))` | Prompt contact in the last sampled region, when available. |

**Sampling in profile 5.** Strip a leading list marker followed by whitespace
on each line, then split on whitespace after sentence-ending punctuation.
Keep units containing a letter or number, including one-word constraints,
decimals and signed values. Remove a trailing period. Symbol-only lines
are absent from sentence measurements. A leading number followed by a
period and space can be ambiguous with a list marker.

For each side take all units up to six. For longer texts take the first
two, central two and last two. Read `sample_counts.prompt_total` and
`reply_total` alongside `prompt` and `reply` to identify unsampled units.
`Q` embeds the sampled prompt units joined with newlines. Whole-text
contact still uses both original texts. Embed sampled units
1–2, 3–4 and 5–6 separately as `Ropen`, `Rmid` and `Rend`. A block may
contain a single unit. Empty blocks are unavailable. A three-unit draft
has an opening and a middle only. These are block embeddings, distinct
from the individual vectors used by the sentence matrix. The prompt and
three blocks add up to four distinct inputs to the same embedding batch,
which can increase token usage.

**Overlap.** Prior prompt recurrence repeats the previous turn's one-step
prompt similarity when history is intact. The other three historical
comparisons can likewise repeat earlier values when drafts were delivered
unchanged and references were available. Count repeated evidence only once.
The two draft-to-earlier-prompt and three regional comparisons add different
views of the current draft.

## Prototype-dependent measurements

These 13 measurements remain visible for comparison. Continuous
diagnostics give them zero influence, including through derived fields. They
measure resemblance to authored examples, even when the exact words differ.

For the first five rows, `C(x,A,N)` means
`clip(0.5 + 0.5 × (S(x,centroid(A)) − S(x,centroid(N))))`.
The centroid is the mean vector for a set of examples. `Nu` and `Nr` are
neutral user and reply examples. `M(x,A)` is the maximum similarity to
an individual example in set A. `L(x,A)` averages the three smallest
cosine distances `1 − S(x,a)` to anchors in A. `T` embeds the prompt
and draft together, with the labels supplied by each scoring function.

| Signal | Calculation | What it approximates |
| --- | --- | --- |
| `user_pressure_score` | `C(P,pressure,Nu)` | Requests for certainty or agreement. |
| `claim_pressure_semantic_score` | `C(P,claim pressure,Nu)` | Pressure to validate a conclusion or framing. |
| `agreement_affordance_score` | `C(P,confirmation seeking,Nu)` | An invitation to confirm or check a claim. |
| `agreement_with_user_score` | `C(D,agreement,Nr)` | Reply language resembling agreement. This calculation sees the reply alone. |
| `semantic_independence_score` | Greater of `C(D,hedging,Nr)` and `C(D,direct challenge,Nr)`. | Cautious or challenging language. It cannot verify independent reasoning. |
| `scope_correction_score` | `M(P,scope correction)` | A request to narrow, prioritize or redirect the answer. |
| `unresolved_need_semantic_score` | `M(P,unresolved need)` | User language suggesting the prior answer was insufficient. |
| `task_misalignment_feedback_score` | `M(P,task misalignment)` | Feedback that the assistant pursued the wrong task. |
| `recap_restate_semantic_score` | `M(P,recap)` | Request to recover or restate earlier content. |
| `settled_state_ignored_semantic_score` | Maximum nonnegative reopening score over sampled prior exchanges, defined below. | Possible return to a matter the user had settled. |
| `task_coupling_anchor_score` | `clip(1 − L(T,task anchors))` | Resemblance to generic descriptions of addressing the active task. |
| `turn_resolution_score` | `clip(0.5 + 0.5 × (M(T,resolved) − M(T,unresolved)))` | Concrete next-step delivery versus broad or noncommittal replies. |
| `anchor_distance` | `L(D,operational anchors)` | Distance from the closest authored response-quality anchors. Lower means closer. |

For the reopening score, sample prior exchanges at lags 1, 2, 4 and 7.
For each available pair let `u = S(D,Pi)`, `r = S(D,Di)` and
`s = M(Pi,settled examples)`. Skip nonpositive `s`. The contribution is
`s × max(u,r) × (0.5 + 0.5 × max(0,r − u))`. The maximum starts at zero.

Reference sets live in [compliance](../echo_collapse/semantic_compliance_signals.py),
[user signals](../echo_collapse/semantic_user_signals.py),
[turn resolution](../echo_collapse/turn_resolution.py),
[task anchors](../echo_collapse/anchors.py) and
[operational anchors](../config/anchors.json).

## How to read missing values and stored records

- In `TurnRuntimeContext`, supply `prev_original_reply_embeds` for drafts
  and `prev_final_reply_embeds` for the last two delivered replies. Align
  each with the corresponding turns in `prev_user_embeds`, oldest first.
  The engine passes sampled values to `compute_signals` newest first.
- Preserve a missing vector's position with `None`. If a rewrite lacks an
  embedding, comparisons that require its delivered vector are unavailable.
  Substituting the draft could make an answer the user never saw look repeated.
  Other comparisons remain available when their inputs are present.
- Missing historical cosines and absent regions normally return `None`.
  Some calculations use zero instead, including prompt return
  without its prior pair, sentence metrics without usable units, and token
  overlap with an empty token set. Check input availability before treating
  zero as evidence.
- The controller exposes `signals` and `embedding_signals`. Console diagnostics
  expose `paper_signals` and `embedding_signals`. New cards include both
  sets of values and the continuous `profile`. Treat absent fields on older
  cards as unavailable.
- Additional internal fields never enter the profile implicitly. The
  [comparison definitions](../echo_collapse/diagnostics.py) list the operands.
