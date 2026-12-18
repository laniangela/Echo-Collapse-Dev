# Semantic inventory for conversational diagnostics

Start with the relationship we want to observe. Specify what should make it
stronger, what should make it weaker and what the same observation could
mean in a successful conversation. Use those distinctions to choose the
mathematics. Decide when to flag a possible issue separately.

These eight questions are design candidates. They can overlap. They are
neither eight required scores nor eight types of failure. The [version 4
profile](DIAGNOSTICS.md#reading-the-running-profile) provides 14 intermediate
differences and seven experimental interactions. The running adequacy rule still
uses selected measurements and differences directly.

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
request more than the new one? A repeated answer unrelated to either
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

Keep this as **context** until a measure can distinguish added information
from paraphrase. The existing inputs cannot establish conversational
advancement. Unlike question 2, this asks about the previous answer as a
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

**Question.** Is current prompt–draft contact lower than the contact in
one or both preceding completed exchanges?

**Stronger evidence of a sustained decline** requires two consecutive
decreases. A single drop after stable contact describes an abrupt change.
A rise after a drop describes a different trajectory. Keep the ordered
contact values and both adjacent differences. With one prior exchange
only a single change is observable.

**Contrast.** Compare contact sequences 0.8 → 0.6 → 0.4 and
0.8 → 0.3 → 0.4. The endpoints agree, but the second sequence ends in
recovery. A switch from explanation to a short numerical answer can lower
contact while improving usefulness.

Keep this as **context** unless a proposed interaction adds information
beyond the two differences. Prior contact measures how earlier answers
matched their own requests. It supplies no universal standard of quality.

### 7. Sustained decline within a draft

**Question.** Does contact with a fixed request decrease through successive
parts of the same draft?

**Stronger** when both the opening-to-middle and middle-to-ending declines
grow. **Weaker** when either segment flattens or reverses. Inspect absolute
opening contact. A weak opening that stays weak shows little decline.

**Contrast.** Compare 0.8 → 0.6 → 0.4 with 0.8 → 0.4 → 0.4.
Only the first declines twice. An explanation that moves from a restatement
to an example can have this shape without losing relevance.

### 8. Recovery within a draft

**Question.** After contact falls from opening to middle, how much does it
rise again toward the end?

**Stronger** when a clear initial loss is followed by a larger rebound.
Separate the size of the rebound from whether the ending returns to the
opening level. A rise without an earlier loss is increasing contact.
Without all three blocks, a full trajectory is unknown.

**Contrast.** Compare 0.8 → 0.3 → 0.8 with 0.8 → 0.8 → 0.8.
Both have identical endpoints. Only the first recovers. Repeating the
question at the end can mimic recovery without contributing an answer.

Treat questions 7 and 8 as two readings of one ordered sequence. The
regional embeddings sample blocks of text. They cannot establish logical
progression. With only two available blocks, report their change alone.

## Evidence and design order

The [paper findings](FACTOR_FINDINGS.md) motivate the following priorities.
They describe variation in the original study and supply no diagnostic
cutoffs. The regional measurements came later.

| Priority | Meaning to test | Reason |
|---|---|---|
| First | Request coverage and draft density (4–5) | Factor 3 gives the strongest support for studying the two directions together. Test the existing product against the simpler gap. |
| Second | Persistence under changed versus repeated prompts (1–2) | Factors 2 and 7 motivate the distinction. Test requested repetition and a correct short answer as controls. |
| Third | Decline and recovery within a draft (7–8) | The order of the same three observations changes the meaning. Preserve it before selecting any summary. |
| Context | Shared reference and historical contact (3, 6) | Factor 5 motivates examining prompt–reply relationships. Neither advancement nor worsening quality follows from similarity alone. |

The 21 conversation-derived signals and two delivered-reply similarities
do not establish factual accuracy, agreement, pressure or user intent.
The study's stance and prototype-dependent findings do not justify adding
word lists or prototype scores. Token overlap remains useful for inspecting
shared wording without equating it with semantic contact.

Before adding a formula, show a pair of cases it distinguishes better than
the existing components. Specify a counterexample that should prevent a
quality judgment. If the available evidence cannot support the proposed
meaning, keep the observations separate or replace the question.
