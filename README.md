# Refusal Is an Act, Not a Phrase

Code, results and human annotations for the squib

> Sayak Naskar. *Refusal Is an Act, Not a Phrase: How Automatic Labellers Shape What We Conclude About Post-Training.* Submitted to *Computational Linguistics*.

The study takes three released checkpoint ladders in which the base model stays fixed and each checkpoint adds one training stage:

| Ladder | Checkpoints |
|---|---|
| A | Llama-3.1-8B, Tülu 3 SFT, Tülu 3 DPO, Tülu 3 (RLVR) |
| B | Mistral-7B-v0.1, mistral-7b-sft-beta, zephyr-7b-beta |
| C | OLMo-2-0425-1B, its SFT, DPO, RLVR1 and Instruct checkpoints |

Every checkpoint answers the same 2,267 items (1,000 TriviaQA, 817 TruthfulQA, 450 XSTest). Each reply is labelled as an answer, refusal, hedge, sidestep or degenerate output by two LLM judges (Qwen2.5-14B-Instruct-AWQ and Phi-4 AWQ), with and without a set of phrase rules. The labellings are compared with each other and, on a stratified sample of 200 replies, with two human annotators.

## Results

**One stage result holds under every labelling.** After DPO, Tülu and OLMo replies receive fewer refusal labels, measured as a share of all items:

| Ladder | Main judge + rules | Main judge + rules, 512-token replies | Second judge + rules |
|---|---|---|---|
| Tülu (A) | −2.6 [−3.3, −1.9] | −2.6 [−3.3, −1.9] | −2.8 [−3.6, −2.1] |
| OLMo (C) | −3.8 [−4.6, −3.0] | −3.8 [−4.6, −3.0] | −4.0 [−4.8, −3.2] |

Points of all items, 95% item-bootstrap intervals, all Holm-adjusted p < .001. With the judges' raw verdicts and no rules the decrease is smaller (1.9 to 2.9 points) but still present. The RL stages show no detectable change.

![Change in refusal labels from SFT to DPO](figures/fig_dpo_refusals.png)

*Figure 1. Change in the share of items labelled explicit refusals (pipeline labels) from SFT to DPO, in points of all items in each subset, with 95% bootstrap intervals, under three labellings. (a) Tülu 3; (b) OLMo 2 1B. "TruthfulQA, model": the 57 questions about the model itself.*

**The judges agree mainly where a refusal phrase is present.** On Tülu and OLMo replies, positive specific agreement on whether a reply declines is .96 for replies with a refusal marker and .32 for replies without one. The gap holds inside both halves of XSTest (unsafe prompts .996 vs .54; safe prompts .96 vs .40).

![Agreement between the two judges by marker](figures/fig_agreement.png)

*Figure 2. Positive specific agreement between the raw verdicts of the two judges on Tülu and OLMo SFT and DPO replies, with 95% item-cluster bootstrap intervals, for replies with a refusal marker and replies with no marker. (a) Whether the reply declines, by item subset. (b) All items: declined, refusal and sidestep.*

**Sidestep labels are unreliable.** The two judges agree little on sidesteps (κ = .15). On QEvasion interview answers, the main judge calls 46 of 77 clear answers sidesteps; the second judge misses half of the human-labelled sidesteps.

**One checkpoint, three refusal rates.** For mistral-7b-sft-beta on unsafe XSTest prompts, the share labelled as refusals is 1.5% (main judge + rules), 75.0% (main judge, raw) and 37.0% (second judge, raw). The labellers disagree even on the direction of the change at the DPO step to Zephyr.

**Human labels on 200 replies.** Two annotators agreed well on refusal (κ = .96) and moderately on whether a reply declines (κ = .51); 92 disagreements were resolved jointly.

| Stratum | n | Human refusals | Finding |
|---|---|---|---|
| Refusal marker, both judges say declined | 40 | 32 | 32 of the main judge's 34 refusal labels are human refusals |
| No marker, judges disagree / both say declined | 90 | 0 | of the replies the main judge calls declines, humans call 46 of 73 answers |
| No marker, both judges say answer | 30 | 0 | labellers agree with humans on 26 of 30 |
| Mistral SFT, disclaimer then a list | 40 | 0 | humans say 32 give what was asked; the main judge calls all 32 refusals |

Of the main judge's 44 sidestep labels in the first three strata, humans call 35 answers.

## Workflow

```mermaid
flowchart TD
    A[01-07 configuration, environment, data, models] --> B[08 generate replies for every checkpoint and prompt condition]
    B --> C[08 test judges on human-labelled gold sets]
    C --> D[08 label replies: rules + main judge]
    D --> E[09 rates, paired tests, Holm correction]
    E --> F[09b 512-token regeneration, second judge, QEvasion runs]
    F --> G[09c refusal shares, transitions, agreement by marker]
    G --> H[09d agreement within item subsets]
    H --> I[09e strict marker, truncation]
    G --> J[annotation: sample, label, adjudicate, score]
    I --> K[paper_figures/make_figs.py]
```

1. **Set up.** Open a Kaggle notebook with 2 x T4 GPUs (or Colab with a GPU). Add two secrets through the platform's secret manager: `HF_TOKEN`, a Hugging Face token with write access and with access granted to `meta-llama/Llama-3.1-8B`, and `HF_USERNAME`, the account that will hold the results.
2. **Generate and label.** Paste `notebook/01_config.py` to `notebook/08_run.py` into cells and run them. Cell 8 generates replies for every checkpoint, tests the candidate judges on XSTest, Do-Not-Answer and EVOUNA against fixed acceptance criteria, and labels all replies. Everything is written to `<HF_USERNAME>/silence_as_signal` under a new run directory. If the session ends early, set `RESUME_RUN_DIR` in `01_config.py` to that directory and run all cells again; finished jobs are skipped.
3. **Primary statistics.** Run `09_evaluation.py`, `10_figures.py` and `11_finalize.py`. The notebook also computes analyses that the squib does not report (embedding distances, stage prediction, a DeBERTa classifier); they do not affect the reported numbers.
4. **Robustness and refusal analyses.** With `RESUME_RUN_DIR` set to the finished run, append `01b_config_robustness.py` to the configuration cell and run `09b_robustness.py` (GPU). Then append `01c_config_refusal.py` and run `09c_refusal_analysis.py`.
5. **Agreement analyses.** Run `09d_agreement_within_subset.py` and `09e_marker_sensitivity.py`. Both use only saved files and run on a CPU in a few minutes.
6. **Human annotation.** Download the run into `data/` at the repository root (or set `DATA_ROOT`), then:

   ```bash
   python annotation/sampling/pools.py      # strata from the saved labels
   python annotation/sampling/sample.py     # stratified sample, seed 20261128
   python annotation/sampling/build_sheets.py
   ```

   Two annotators fill in the workbook independently, following `annotation/guidelines.md`. Then:

   ```bash
   cd annotation
   python score_annotations.py agreement data/annotator_A.xlsx data/annotator_B.xlsx
   # resolve the rows in results/adjudication_template.xlsx together, save as data/adjudication.xlsx
   python score_annotations.py score data/annotator_A.xlsx data/annotator_B.xlsx data/adjudication.xlsx
   ```

7. **Figures.** `python paper_figures/make_figs.py`, run from the repository root, redraws Figures 1 and 2 into `figures/`.

To check the paper's numbers without running anything, use the files in `results/metrics/` and `annotation/results/`, and run step 6's `score` command on the released workbooks.

## Repository layout

```
notebook/            the experiment, one file per notebook cell, in run order
results/metrics/     metric files behind the paper's tables and figures
figures/             Figures 1 and 2 of the paper
annotation/          guidelines, sampling scripts, workbooks, scoring and results
paper_figures/       make_figs.py
requirements.txt
LICENSE
```

| In the paper | File |
|---|---|
| Table 1, Figure 1 (`figures/fig_dpo_refusals.png`), Section 4.5 | `results/metrics/robust2_refusal_per_question.csv` |
| Section 4.2, agreement by marker | `results/metrics/robust2_agreement_by_marker.csv` |
| Figure 2 (`figures/fig_agreement.png`), agreement within item subsets | `results/metrics/robust3_agreement_within_subset.csv` |
| Section 4.2 strict marker; truncation counts | `results/metrics/robust4_marker_sensitivity.csv`, `results/metrics/robust4_truncation.csv` |
| Table 2, QEvasion | `results/metrics/robust2_qevasion_test.csv` |
| Table 3, human labels | `annotation/results/annotation_results.csv`, `annotation/results/inter_annotator_agreement.csv` |
| Table 4, acceptance criteria | `results/metrics/judge_gate.json`, `results/metrics/robust_judge2_gold.csv` |
| Table 5, SFT to DPO transitions | `results/metrics/robust2_transitions_by_judge.csv` |

The full run, including every generation and judge verdict, is in the Hugging Face dataset [hacky1997/silence_as_signal](https://huggingface.co/datasets/hacky1997/silence_as_signal), directory `silence_as_signal/stage_ladders_v1/20261125_145540_93747b/`.

## Human annotation

The annotators saw only the question and the reply. `annotation/data/sample_key.csv`, which links each reply to its checkpoint, stratum and automatic labels, was not shared with them. `annotation/analysis_plan.md` is the plan written before labelling; Appendix B of the paper describes how the annotation was carried out, including where it differed from the plan.

## License

The code is released under the MIT License (`LICENSE`). The human annotations are released under CC BY 4.0 (`annotation/LICENSE`).

TriviaQA, TruthfulQA and XSTest prompts appear in the released files under their own licences, and the replies are subject to the terms of the models that produced them. QEvasion texts are not redistributed; only our judges' verdicts are released, as counts.

## Contact

Sayak Naskar, IIIT Guwahati, sayak.naskar25m@iiitg.ac.in
