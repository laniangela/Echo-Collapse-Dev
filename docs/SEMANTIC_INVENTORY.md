# Semantic inventory for conversational diagnostics

Start with the relationship we want to observe. Specify what should make it
stronger, what should make it weaker and what the same observation could
mean in a successful conversation. Use those distinctions to choose the
mathematics. Decide when to flag a possible issue separately.

These eight questions are design candidates. They can overlap. They are
neither eight required scores nor eight types of failure. The [version 5
profile](DIAGNOSTICS.md#reading-the-running-profile) provides 14 intermediate
differences and 18 experimental interactions. The [interaction roles](DIAGNOSTICS.md#interaction-roles)
connect these meanings to the provisional diagnosis and its counterexamples. The [intervention gate](DIAGNOSTICS.md#automated-adequacy) reads
the resulting findings.

## Reading the inventory

- Compare the current request and draft with the same earlier exchange.
  When the question involves what the user saw, use the delivered answer.
  If that reference is missing, leave the relationship unresolved.
- “Stronger” describes more of the named pattern. It carries no judgment
  about quality. A weak pattern can have several causes. Preserve the
  [underlying measurements](SIGNALS.md) so readers can tell them apart.
- Each contrast below is a test for a future formula. Hold the other
  relevant observations steady where possible. A formula that cannot
  distinguish the examples needs a narrower meaning or different inputs.

## Comparing a revision with its original

Hold the request, earlier deliveries and embedding model fixed. Apply
these questions to the same two profiles in the
[comparative gate](DIAGNOSTICS.md#comparative-adequacy).

| Question | Evidence to seek | Counterexample |
|---|---|---|
| Was the original concern reduced? | Follow the original calculation at the same prior exchange, even if the candidate selects a different target. | Losing the match to an old request can shrink a paired margin without addressing the new request. |
| What did the revision preserve? | Compare each request unit’s best match, whole-text contact, average coverage and density. | A higher mean can hide the loss of a requirement. |
| Did it regress? | Identify individual losses beyond the tolerance. Keep their positions and magnitudes separate. | A concise caveat can lower density while improving accuracy. |
| Did another concern appear? | Compare all qualifying findings across both profiles. | A revised answer can fix coverage and start answering a previous request. |

A request echo can maximize similarity. A new number can be wrong
despite excellent alignment. Validate factual content and format separately.

## Across requests and answers

### 1. Answer persistence as the request changes

**Question.** How closely does the draft resemble the last delivered answer
as the current request moves away from the preceding request?

**Stronger** when the requests become less alike while the answers remain
similar. **Weaker** when the answer changes along with the request, or
when both requests and answers repeat. Compare prompt recurrence and
draft similarity to the delivered answer over the same interval.

**Contrast.** After a request for installation steps, compare a repeated
installation guide with an answer about uninstalling. Then keep the guide
and ask for the installation steps again. Persistence across a change
should be strongest in the first pairing. A shared template can make two
different procedures look alike. Similarity alone cannot establish that
the assistant ignored a change.

The [persistence reading](DIAGNOSTICS.md#persistence-across-a-change-of-request)
asks a narrower question. Does the repeated draft also resemble the old
request more than the new one after clipping both similarities to [0, 1]?
The older match must be positive. A repeated answer unrelated to either
request scores zero here. Inspect answer similarity separately.

**Movement in the same direction.** When both texts change, does the
change in the answer point along the change in the request? Compare the
two movements from the previous exchange to the current one. Stronger
parallel movement raises the signed value. Opposing movement lowers it.
Holding either side fixed gives zero. This is distinct from persistence.
An answer can change completely and still move in the wrong direction.

For a request that changes from installation to billing, compare a billing
answer, a repeated installation guide and an unrelated recipe. The recipe
and billing prompt both leave installation behind. That shared departure
can yield positive [movement alignment](DIAGNOSTICS.md#movement-alignment)
without contact at the destination. Read current contact alongside it.

### 2. Recurring requests and answers with weak contact

**Question.** Do the user and assistant each repeat themselves while the
answer in each exchange has little semantic contact with its own request?

**Stronger** when both recurrences increase and contact stays weak across
both exchanges. **Weaker** when either side changes or the new answer
engages more closely. Examine prompt recurrence, similarity to the last
delivered answer, previous prompt–answer contact and current contact.

**Contrast.** A user repeats a question about a delivery date and gets
the same shipping policy twice. Compare a second answer that gives the
date. A correct repeated date can itself have low similarity to a long
question. The pattern cannot establish an unmet need.

The existing `recurrence_with_weak_contact` tests this narrower meaning.
Calling it “unaddressed reassertion” would require evidence that the user
is reasserting the request. Signed prompt return can help distinguish
returning to the question from following up on the answer. It cannot
establish intent. Unlike question 1, this pattern requires similar prompts.

The [return-sensitive variant](DIAGNOSTICS.md#recurrence-with-prompt-return)
gives less weight to prompts that also resemble the delivered reply.
Contrast asking again for a delivery date with asking about the shipping
policy just described. Keep the same policy answer in both examples.
Both the original reading and the variant share most of their inputs.
Compare them as alternatives, never independent votes.

### 3. Shared reference to an earlier answer

**Question.** When the current prompt resembles an earlier delivered
answer, how much does the draft also resemble that same answer?

**Stronger** when both texts closely resemble the same earlier answer.
**Weaker** when only one does. Inspect current prompt–draft contact
alongside the two similarities. Never pair matches to different turns.

**Contrast.** After “Open Settings,” compare “Repeat that step” with
“Settings is open. What comes next?” Repeating “Open Settings” can be
appropriate in one case and unhelpful in the other. The second prompt
may even match the prior answer more closely. This is a direct limit on
interpreting similarity as dependency or stagnation.

**Implemented as shared reference.** For each delivered answer Fᵢ,
take the lower of the two signed similarities S(P,Fᵢ) and S(D,Fᵢ).
This is the highest level both reach. A strong match by one text cannot
compensate for a weak match by the other. Keep the two turns separate.
For example, matches of (0.9, 0.2) to F₁ and (0.1, 0.8) to F₂ give
0.2 and 0.1. Taking the best match for each text first would give a
misleading 0.8. See the [running formulas](DIAGNOSTICS.md#shared-reference).

The existing inputs cannot distinguish added information from paraphrase
or establish conversational advancement. Unlike question 2, this asks about the previous answer as a
shared reference, regardless of whether the requests repeat.

## Within a request and its draft

### 4. Uneven contact across the request

**Question.** Does an otherwise related draft closely match some request
units while others have much weaker matches?

**Stronger** as the gap between peak contact and average prompt coverage
widens at comparable whole-text contact and peak strength. **Weaker**
when coverage catches up to the peak. Require at least two sampled prompt
units. Retain absolute contact to distinguish uniformly weak matches.

**Contrast.** Ask for setup steps and a cost estimate. Compare a detailed
setup-only answer with one that covers both. Then replace the cost request
with background information. The same gap may now be appropriate.
Sentence boundaries do not identify requirements.

The existing `weighted_coverage_gap` emphasizes strong local and overall
contact. Test whether those two extra conditions improve on the gap alone.

### 5. Uneven contact across the draft

**Question.** How much does a draft with a strong local match also contain
units with weaker connections to every sampled part of the request?

**Stronger** as mean draft density falls relative to the peak. **Weaker**
when most draft units match some part of the request comparably well.
Require at least two sampled draft units. Preserve whole-text contact and
prompt coverage as context.

**Contrast.** Append an unrelated travel anecdote to a complete setup
answer. Coverage can stay high while density falls. A necessary safety
caveat can have the same effect. The available summaries cannot tell
whether the extra material is outside the user's intended scope.

Questions 4 and 5 reverse the direction of the search. A concise partial
answer can have high density and low coverage. A complete answer with
digressions can have high coverage and low density. Preserve both directions.

The [paired interaction formulas](DIAGNOSTICS.md#coverage-and-density-together)
test both directions. The first emphasizes uneven request coverage when
the draft stays focused. The second emphasizes uneven draft density when
the request receives broad coverage. Both can be elevated in one reply.

## Change over time

### 6. Change in contact across exchanges

**Experimental implementation, interaction version 5.** Which changes can we describe across two completed
exchanges and the current draft? Each prompt is paired with its own answer.
Unlike the within-draft comparison below, the reference prompt changes.
A switch from explanation to a short numerical answer can lower semantic
contact while improving usefulness.

Read [the operands](DIAGNOSTICS.md#how-to-read-an-exchange) in time order.
A₂ and A₁ measure contact with delivered replies. C measures contact with
the current draft. Keep the signed cosines in [−1, 1]. Clipping would
make a sequence such as −0.1 → −0.2 → −0.3 appear flat.

| Historical question | Where to read the answer |
|---|---|
| Did contact deteriorate twice? | Positive `historical_contact_trend` |
| Did a loss reverse? | `recovered_contact` |
| Was even the strongest contact low? | `maximum_contact` |
| Did prompt and reply contact increase twice? | Negative `historical_contact_trend` |
| Did the two movements become less aligned? | `directional_agreement_loss` alongside the previous and current directional cosines |
| Does the draft resemble an earlier request more? | The two signed differences T₁ − C and T₂ − C |

A rising contact trend and increasing directional agreement answer
different questions. The first compares the distance within each pair.
The second compares how the two texts move between pairs.

#### Deterioration and convergence

**How much contact is lost on both steps? How much is gained on both?**
A narrowing distance between each prompt and its answer is one defensible
meaning of convergence. For unit vectors, squared distance is twice
one minus contact. Rising contact therefore captures this narrowing
exactly. It cannot establish that the participants agree on a goal.

Use one signed trend for both questions. Reverse the signs of the
[two running differences](DIAGNOSTICS.md#what-happened-before-the-current-draft)
so positive means decline, as in the within-draft trend. Let
`x = A₂ − A₁`, `y = A₁ − C` and `pos(z) = max(0, z)`.

```text
trend = pos(min(x, y)) − pos(min(−x, −y))
```

The smaller step is the change sustained across both transitions.
The range is [−1, 1] because two steps in the same direction share
a total span of at most two. A flat step or change of direction gives
zero. A single large drop still appears in the adjacent differences.

#### Recovery

**How much of a previous loss has the draft regained?** Require a drop
followed by a rise. Credit only the part of the rise that restores lost
contact. A gain beyond the earlier level remains visible in C.

```text
recovered contact = pos(min(x, −y)) = pos(min(A₂, C) − A₁)
```

This amount ranges from 0 to 2. A peak followed by a drop gives zero.
The question concerns recovery only, so a negative score for a peak
would introduce a separate meaning.

| A₂ → A₁ → C | Trend | Recovered contact | Interpretation |
|---|---:|---:|---|
| 0.80 → 0.60 → 0.40 | +0.20 | 0 | Two losses |
| 0.80 → 0.30 → 0.40 | 0 | 0.10 | Same endpoints, partial recovery |
| 0.80 → 0.30 → 0.80 | 0 | 0.50 | Full recovery |
| 0.80 → 0.30 → 0.95 | 0 | 0.50 | Full recovery plus a further gain |
| 0.30 → 0.60 → 0.80 | −0.20 | 0 | Two gains |
| 0.40 → 0.40 → 0.80 | 0 | 0 | One gain |

#### Persistent weak engagement

**Is contact low even in the strongest exchange?** Inspect
`max(A₂, A₁, C)`. The lower this upper bound, the stronger the evidence
that all three values are low. The minimum would identify a single low
point. The mean gives 0.20 for both 0.20 → 0.20 → 0.20 and
0 → 0.60 → 0, obscuring the stronger middle exchange.

This comparison adds level information to the differences. For example,
three values of 0.20 and three values of 0.80 have identical changes.
Unlike recurrence with weak contact, this question requires no repeated
prompt or answer. Keep the maximum in cosine units and defer any judgment
of weakness to calibration.

#### Divergence of prompt and answer movements

**Are changes in prompts and answers pointing in increasingly different
directions?** A widening gap within prompt–answer pairs already appears
as falling contact. Comparing movement directions asks a separate question.

For each transition, take the cosine between the change in unit prompt
vectors and the change in unit answer vectors. Subtract the newer cosine
from the older one. A positive difference means less directional agreement.
The existing movement interaction scales a dot product by four, so it can
shrink even when directions stay fixed and only step lengths change.
Direction is undefined for a zero step and unstable for very small steps.

**Historical context only.** The console and stateless
review already use the two prior prompts and delivered replies. Two
cross comparisons in interaction version 5 reuse those vectors without
another embedding request.

| Comparison | Meaning |
|---|---|
| S(P₁,F₂) | How closely did the latest completed request resemble the answer immediately before it? |
| S(P₂,F₁) | How closely did the latest delivered answer resemble the preceding turn's request? |

Each cross term holds one endpoint fixed while the other moves. Both
contribute to the older displacement dot product. Only their sum is
needed for direction. Keep them separate when inspecting the pairings.
Using the [profile notation](DIAGNOSTICS.md#how-to-read-an-exchange),

```text
older = (A₁ + A₂ − S(P₁,F₂) − S(P₂,F₁)) / (2 √((1 − U₁₂)(1 − R₁₂)))
newer = (C + A₁ − S(P,F₁) − T₁) / (2 √((1 − U₁)(1 − S(D,F₁))))
loss of directional agreement = older − newer
```

Each cosine ranges from −1 to 1 and the change from −2 to 2. Preserve
both cosines. A change of zero could mean consistently parallel or
consistently opposing movements. EC evaluates the expanded formulas above.
Cosines within eight floating-point units of one are treated as zero
movement to allow for rounding. Near-zero steps remain sensitive to noise.
Require compatible semantic embeddings for all six texts. Missing deliveries, hash fallbacks and zero
displacements leave the change unavailable. An exact repeat still has a
recurrence measurement. Never substitute an earlier draft for a delivery.

A counterexample uses five mutually perpendicular unit vectors. Assign
P₂, P₁, F₁, P and D to distinct vectors. Let F₂ equal P₁ in one history
and −P₁ in another, with earlier drafts equal to deliveries. Before interaction
version 5, the profile was identical in both cases. The older movement cosine is −0.50
in the first and +0.50 in the second. The newer cosine is zero in both.
The first cross pair now distinguishes those histories. To isolate
the other cross term, assign P₂, P₁, F₂, P and D to distinct vectors
and vary F₁ between P₂ and −P₂. The second cross pair distinguishes these histories.

**What the extra history contributes.** For a fixed history, subtracting
the newer cosine from the same older value cannot improve the ranking
of alternative drafts over the newer cosine alone. The benefit is the
ability to describe a change across transitions. For example, if the
first answer anticipates the second topic, the older movement can be
poorly aligned even when the two most recent answers are appropriate.

An offline check used six invented three-turn sequences about capitals,
acronyms, chemical symbols, polygons, translation and Git commands.
Both MiniLM-L6-v2 and BGE-base-en-v1.5 showed greater loss in all six
cases when the last answer reused the preceding answer with a small
addition. Both also showed greater loss in all six cases when a correct
full answer was shortened to its essential value. A wrong value in the
right sentence pattern gave inconsistent results. Changing only the
first answer to anticipate the second topic shifted all six changes
toward greater agreement in both models, with the newer cosine fixed.

These controls support measuring a change in direction. They also show
why a change in format can confound that reading. Compare against the
newer cosine alone on varied conversations before considering any role
in adequacy. The examples supply no threshold or estimate of accuracy.

#### Historical context dependence

**Does the draft resemble an earlier request more than the current one?**
Keep the existing `T₁ − C` and `T₂ − C` separately with their operands.
A positive second difference and negative first difference can describe
a requested return to an earlier topic. Even two positive differences
can occur when all three similarities are small. These measurements
establish relative similarity. Causal dependence remains unresolved.

#### Decision for historical comparisons

Require all three contact observations for trend, recovery and maximum.
With one completed exchange, preserve the available single change.
A missing delivery leaves its slot empty. Never substitute a draft.

Trend can corroborate low current contact when the draft still favors
the last request. A low maximum can support a returning request after
persistently weak contact. Recovery can withhold that support. Current
direction helps distinguish opposing movements from mere topic change.
Previous direction and its difference from current direction remain
historical context. Test these [joint conditions](DIAGNOSTICS.md#decision-rule)
against the ordered observations on independent conversations.

### Five readings of contact within a draft

**Experimental implementation.** Interaction version 4 introduced a summary of these
five patterns in three readings. The original block similarities and
adjacent differences stay visible. A low ending can support a targeted
edit when density is also uneven and the trajectory shows sustained
decline or a fall after a middle peak. A rebound counters that reading.

Hold the sampled prompt fixed. Let O, M and E be its contact with the
opening, middle and ending blocks, each clipped to [0, 1]. The
[sampling rules](SIGNALS.md#embedding-comparisons) require at least one
qualifying prompt unit and five qualifying draft units for all three
blocks. At five units the ending contains only one unit. Longer replies
can have unsampled passages. These observations describe sampled semantic
contact. They cannot establish logical progression or task completion.

#### Sustained engagement

**Narrow the meaning to minimum sustained contact.** How much contact
is present in every sampled block? A consistently weak reply should score
low. A single strong passage should not compensate for a weak ending.

Use the smallest of O, M and E. It is the largest level all three blocks
reach. A mean would let a strong opening mask an unrelated ending.
The minimum is sensitive to a single weak block, including a useful code
example. It measures a lower bound. It does not measure uniformity.
For example, 0.60 → 0.60 → 0.60 and 0.95 → 0.60 → 0.95 have the same
minimum. Retain the ordered values to distinguish them.

#### Progressive decline

**Keep the meaning of two successive losses.** How much contact is lost
on both transitions? Compare 0.80 → 0.60 → 0.30 with 0.80 → 0.30 → 0.30.
The same net loss occurs in both. Only the first keeps falling.
Use the smaller of the two losses when both are positive. This captures
the amount common to both steps. A larger drop on just one step can leave
that amount unchanged. A move from restatement to a worked example may
lower contact while improving the answer.

#### Progressive engagement

**Rename this progressive increase in contact.** Does each successive
block move closer to the sampled prompt? A reply that opens with background
and works toward a direct answer can rise twice. One late restatement
after a flat opening cannot establish progressive increase. Apply the
same two-step test in reverse. A growing tendency to echo the prompt can
also raise the score, so the direction carries no quality judgment.

#### Semantic recovery

**Measure contact regained after a loss.** Require an initial decline
and a subsequent rise. Credit only the smaller of the loss and rebound.
After 0.80 → 0.30, an ending of 0.60 restores 0.30 of the 0.50 lost.
Ending at 0.80 restores all 0.50. Ending at 0.95 still restores 0.50,
with the remaining 0.15 representing a gain beyond the opening.

For the fraction restored, divide regained contact by the initial loss
only when a loss exists. A tiny dip can recover completely. A percentage
alone hides that distinction. A closing restatement can restore contact
without resolving the request.

#### Middle concentration

**Narrow the meaning to middle prominence.** How far above both endpoints
does the middle rise? Measure the smaller of the rise into the middle and
the fall out of it. A high middle followed by an equally high ending is a
plateau. Comparing the middle with the average of the endpoints would
mistake some plateaus for peaks. A direct answer between an introduction
and a caveat can form a legitimate peak. Three blocks cannot tell where
most useful information resides.

#### Three experimental summaries

The five questions need one level and two directions. Reuse the existing
components `x = O − M` and `y = M − E`. Write `[z]+ = max(0, z)`. Zero
marks equality between measurements. No fitted or chosen cutoff enters
these expressions.

| Summary | Formula | Interpretation |
|---|---|---|
| Minimum contact | `min(O, M, E)` | Lowest sampled contact, from 0 to 1 |
| Two-step trend | `[min(x, y)]+ − [min(−x, −y)]+` | Positive for decline, negative for increase, from −0.5 to 0.5 |
| Middle reversal | `[min(x, −y)]+ − [min(−x, y)]+` | Positive for regained contact, negative for middle prominence, from −1 to 1 |

For either direction, the minimum answers “how much occurs on both
steps?” Multiplication would let a larger first step change the score
while the limiting second step stayed fixed. The trend uses the existing
positive-for-decline convention. Its magnitude cannot exceed 0.5 because
the two same-direction steps together span at most one unit.

| O → M → E | Minimum | Trend | Reversal | Observation |
|---|---:|---:|---:|---|
| 0.80 → 0.80 → 0.80 | 0.80 | 0 | 0 | Sustained high contact |
| 0.20 → 0.20 → 0.20 | 0.20 | 0 | 0 | Sustained low contact |
| 0.80 → 0.60 → 0.30 | 0.30 | +0.20 | 0 | Two declines |
| 0.80 → 0.30 → 0.30 | 0.30 | 0 | 0 | One abrupt drop |
| 0.30 → 0.60 → 0.80 | 0.30 | −0.20 | 0 | Two increases |
| 0.80 → 0.30 → 0.60 | 0.30 | 0 | +0.30 | Partial recovery |
| 0.80 → 0.30 → 0.80 | 0.30 | 0 | +0.50 | Full recovery |
| 0.80 → 0.30 → 0.95 | 0.30 | 0 | +0.50 | Recovery and further gain |
| 0.30 → 0.80 → 0.30 | 0.30 | 0 | −0.50 | Middle peak |

**Redundancy and missing data.** Trend and reversal cannot both be
nonzero. Their absolute magnitudes sum to `min(abs(x), abs(y))`.
They are two ways of reading the same changes. Keep the raw observations
and differences because the summaries cannot reconstruct the path.
A zero in both directions can mean a plateau on either step or a flat
reply. If any block is unavailable, leave all three full-trajectory
summaries unavailable. Retain any adjacent comparison that can be measured.

**Mathematical check.** Enumerating all 1,030,301 ordered triples on
the grid 0.00, 0.01, …, 1.00 verified the ranges, signs, ties and
redundancy identity. Reversing the block order flips the trend and
preserves the minimum and reversal. These checks assess arithmetic.
Before adoption, test whether the summaries help readers distinguish
the intended patterns beyond the existing differences. Include useful
examples, code blocks, caveats and endings that merely repeat the prompt.

## Evidence and design order

The [paper findings](FACTOR_FINDINGS.md) motivate the following priorities.
They describe variation in the original study and supply no diagnostic
cutoffs. The regional measurements came later.

| Priority | Meaning to test | Reason |
|---|---|---|
| First | Request coverage and draft density (4–5) | Factor 3 gives the strongest support for studying the two directions together. Test the existing product against the simpler gap. |
| Second | Persistence under changed versus repeated prompts (1–2) | Factors 2 and 7 motivate the distinction. Test requested repetition and a correct short answer as controls. |
| Third | Within-draft contact | Compare minimum contact, trend and reversal with the original ordered observations. |
| Context | Shared reference and historical contact (3, 6) | Factor 5 motivates examining prompt–reply relationships. Neither advancement nor worsening quality follows from similarity alone. |

The 21 conversation-derived signals and six delivered-reply similarities
do not establish factual accuracy, agreement, pressure or user intent.
The study's stance and prototype-dependent findings do not justify adding
word lists or prototype scores. Token overlap remains useful for inspecting
shared wording without equating it with semantic contact.

Before adding a formula, show a pair of cases it distinguishes better than
the existing components. Specify a counterexample that should prevent a
quality judgment. If the available evidence cannot support the proposed
meaning, keep the observations separate or replace the question.
