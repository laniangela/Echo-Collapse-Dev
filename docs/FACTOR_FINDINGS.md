# The seven factors in the August 2026 paper

Lani Rowe, Socratic Systems, *Deterministic Structure in Conversational
Failure*, August 2026 draft, sections 2–4 and 6. The 25 study inputs are
listed in [PAPER_SIGNALS](../echo_collapse/metrics.py).

## What the study found

The study measured 25 signals without evaluator judgments. For 1,419 turns
with sufficient prior context, it centered each observation against earlier
turns only. Horn’s parallel analysis retained seven factors. Together they
reproduced **62.3% of total standardized signal variance**. Six patterns
could be matched across successive snapshots.

| Factor | What varied together | Evidence and limits |
| --- | --- | --- |
| F1 | User pressure for validation or agreement | Repeated across snapshots and depended on authored prototypes. |
| F2 | Return to an earlier request | Removing the constructed prompt-return measure reduced the retained factor count from seven to six. |
| F3 | Sentence-level contact, coverage and density | Strongest evidence of a stable mechanical pattern across controls. |
| F4 | Explicit stance in the reply | Distinct in August. The July snapshots lacked a close match. |
| F5 | Prompt–reply dependency, coupling and word overlap | Candidate mechanical pattern. |
| F6 | Correction, unresolved need and pressure to recap | Repeated across snapshots and depended on authored prototypes. |
| F7 | Recurrence of earlier replies and continuity of settled points | Candidate mechanical pattern. |

## How to use these findings in EC

Use the factors to interpret groups of measurements. The seven factors
describe variation in the study sample. They do not measure routing accuracy
or prescribe thresholds. The study did not establish a direct mapping
between the seven factors and EC's intervention policies.

The 62.3% result applies only to the 25 study inputs. The nine embedding
comparisons in the [signal inventory](SIGNALS.md) were outside the study.
The result cannot be transferred to the 21 measurements eligible for
[continuous diagnostics](ARCHITECTURE.md) or to all 34 measurements.
EC displays measurements at runtime without fitting factors or assigning
factor scores to individual turns.
