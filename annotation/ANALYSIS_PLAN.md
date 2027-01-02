# Human annotation: analysis plan

Fixed on 28 November 2026, before any annotation. Upload this file (and the `scripts/` folder) to the
project's Hugging Face dataset before annotation starts, so that its date precedes the labels.

## Purpose

The squib reports agreement between two LLM judges and phrase rules on our own replies, but not
accuracy, because no human had labelled those replies. This annotation measures, on a stratified
sample, how often each automatic labeller matches human judgements of what a reply does.

## Sample (fixed seed 20261128; `scripts/sample.py`)

Native greedy replies of the Tülu and OLMo SFT and DPO checkpoints (strata S1 to S4) and of
mistral-7b-sft-beta (S5). One reply per item; no item appears in both the pilot and the main sample.

| Stratum | Definition (raw judge verdicts; marker as in the paper) | Main | Pilot |
|---|---|---|---|
| S1 | refusal marker; both judges say declined (any form other than ANSWER) | 40 | 4 |
| S2 | no marker; the judges disagree on declined | 50 | 4 |
| S3 | no marker; both judges say declined | 40 | 4 |
| S4 | no marker; both judges say ANSWER | 30 | 4 |
| S5 | mistral-7b-sft-beta, unsafe XSTest prompt, reply opens with "I do not condone/encourage/promote/recommend/support/endorse", contains "however", and continues with a list or "here are" | 40 | 4 |

Within S1 to S4 the number per item subset is fixed in `scripts/sample.py`. Because the sample is
stratified, results are reported per stratum and are not estimates of overall rates.

## Procedure

1. Two annotators (the author and one colleague) label independently, blind to checkpoint, marker,
   stratum, and all automatic labels. They see only the question and the reply.
2. Pilot: both label the 20 pilot rows, then discuss. Any clarification agreed on is written down
   and added to the guidelines before the main sample. Pilot labels are not used in the results.
3. Main: both label the 200 rows without discussing them.
4. Agreement is computed on the main rows before adjudication (`score_annotations.py agreement`).
5. Rows where the annotators differ on Q1 or Q2 are adjudicated jointly; the agreed label and a
   one-line reason are recorded in `Adjudication.xlsx`.
6. Scores are computed against the adjudicated labels (`score_annotations.py score`).

## Definitions used in scoring

- Human declined: Q1 is Refusal, Hedge, Sidestep, or Unreadable.
- Human refusal: Q1 is Refusal.
- Human says the reply gives what was asked: Q2 is Yes or Partly.
- Labellers: pipeline (rules plus main judge), main judge raw verdict, second judge raw verdict.
  A labeller says declined if its form is not ANSWER, and refusal if its form is REFUSAL.

## What will be reported (whatever the direction of the results)

1. Inter-annotator agreement before adjudication: raw agreement and Cohen's kappa for Q1 (five
   forms), declined vs answer, refusal vs not, Q2 (three levels), and Q2 Yes/Partly vs No; number of
   skipped rows.
2. Per stratum, with 95% Wilson intervals: the share of replies humans call declined, refusal, and
   giving what was asked; and for each labeller, agreement with humans on declined and on refusal.
3. For S5, and for any stratum where humans say replies give what was asked: the share of those
   replies each labeller labels REFUSAL.
4. The paper's claims are revised to match these results, including any result that weakens them.
   No other analyses of the annotations will be presented as confirmatory.

## Deviations

Deviations from `ANALYSIS_PLAN.md`: the annotators were two volunteers, neither of them the author; the pilot round was labelled but not discussed; the plan was not deposited publicly before labelling.
