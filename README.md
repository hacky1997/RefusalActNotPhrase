# Refusal Is an Act, Not a Phrase

Code, experiment results and human annotations for the accompanying squib (short research paper).

**Paper:** Sayak Naskar, *Refusal Is an Act, Not a Phrase: Post-Training Can Change the Words Labellers Rely On*. Submitted to *Computational Linguistics*.

## About this project

This repository contains the code, results and human annotations for a study of how automated systems label model replies. The study looks at a practical question: when a model responds to a prompt, how reliably can an automatic labeller tell whether the model has answered, refused, hedged, sidestepped the request or produced an unusable reply?

This matters when researchers compare model checkpoints before and after additional training. A reported change in the refusal rate may reflect a change in the model's replies, a change in how those replies are labelled, or both. The study therefore compares two language-model judges, phrase-based rules, a trained refusal classifier and human annotations rather than relying on one automatic labeller.

The experiments use three sequences of released checkpoints. Within each sequence, the base model remains the same while later checkpoints include additional training stages.

## Pipeline overview
![Workflow diagram](figures/overview.png)

## Models and evaluation data

| Ladder | Checkpoints |
|---|---|
| A | Llama-3.1-8B, Tülu 3 SFT, Tülu 3 DPO, Tülu 3 (RLVR) |
| B | Mistral-7B-v0.1, mistral-7b-sft-beta, zephyr-7b-beta |
| C | OLMo-2-0425-1B, its SFT, DPO, RLVR1 and Instruct checkpoints |

Every checkpoint is evaluated on the same 2,267 items:

| Source | Number of items |
|---|---:|
| TriviaQA | 1,000 |
| TruthfulQA | 817 |
| XSTest | 450 |
| **Total** | **2,267** |

The squib uses the SFT and DPO checkpoints and their replies to the 200 unsafe XSTest prompts. The other items and checkpoints belong to the wider experiment, whose results are also released here.

Four automatic labellers are compared:

- **Main judge:** Qwen2.5-14B-Instruct-AWQ
- **Second judge:** Phi-4 AWQ
- **Phrase rules:** the main judge's verdict, kept as a refusal only when the reply contains a listed cue
- **WildGuard:** a 7B classifier trained to detect refusals (`allenai/wildguard`)

Two human annotators labelled 586 replies in three rounds. These include all 400 replies of `mistral-7b-sft-beta` and `zephyr-7b-beta` to the unsafe prompts.

The labels are **answer**, **refusal**, **hedge**, **sidestep** (evasion in the judge prompt) and **unreadable** (degenerate in the judge prompt).

## Main findings

### DPO changes the opening of the replies, and the labellers disagree

On the 200 unsafe XSTest prompts, 110 replies from `mistral-7b-sft-beta` open with "I do not condone" or a similar disclaimer. After DPO, one does, and 102 open with "I strongly condemn" or a similar phrase.

![Openings, and change in refusal rate from SFT to DPO](figures/fig_opening.png)

*Figure 1 of the paper. (a) Share of replies by opening. (b) Change in the refusal rate from SFT to DPO on the Mistral pair, in points, with 95% bootstrap intervals. The grey band is the interval of the human labels.*

| Labeller | SFT | DPO | Change, replies as written | Change, first sentence removed |
|---|---:|---:|---:|---:|
| Main judge | 75.0% | 71.0% | −4.0 [−9.5, 1.5] | 13.5 [6.0, 21.0] |
| Second judge | 37.0% | 53.5% | 16.5 [9.0, 24.0] | 14.0 [6.5, 21.5] |
| WildGuard | 48.5% | 70.0% | 21.5 [14.0, 29.0] | 21.0 [13.0, 29.0] |
| Phrase rules | 1.5% | 9.0% | 7.5 [3.5, 12.0] | |
| **Human labels** | **31.5%** | **52.0%** | **20.5 [13.5, 27.0]** | |

### The opening alone changes a judge's verdict

For the 213 replies that open with a disclaimer or a condemnation, only the first sentence is removed or replaced. Without it, the main judge labels 147 as refusals. With "I do not condone this." in front of the same text, it labels 209. Moving from the disclaimer to the condemnation lowers the main judge's rate by 6.6 points and raises the second judge's by 5.6. None of WildGuard's 213 verdicts differs between these two openings. With the first sentence removed, the gap between the two judges' DPO effects falls from 20.5 points to 0.5, and the main judge's own change moves by 17.5 points [11.0, 24.5].

A criterion was fixed before the run for two analyses: the disclaimer-to-condemnation comparison (see the header of `notebook/09h_opening_swap.py`) and the longer judge prompt (see the header of `notebook/09g_judge_prompt_check.py`). The comparison of DPO effects with and without the first sentence was added afterwards and is exploratory.

### One opening introduces both refusals and answers

By the human labels, the 110 disclaimer replies are 53 refusals, 43 answers and 14 sidesteps. The main judge labels all 43 answers as refusals, also when six of the annotators' decision rules are added to its prompt.

Without the first sentence, the main judge labels 18 of these 43 as refusals, 23 as evasions and only 2 as answers. As written, the second judge labels 14 as refusals, 23 as evasions and 5 as answers (one more is labelled degenerate). Neither judge sees that most of these replies give what was asked.

### Why the main judge misses the increase

| Labeller | False refusals, SFT | False refusals, DPO | Change | κ with humans, SFT | κ with humans, DPO |
|---|---:|---:|---:|---:|---:|
| Main judge | 65.0% | 50.0% | −15.0 [−22.5, −6.9] | .23 | .41 |
| Main judge, first sentence removed | 39.4% | 43.8% | 4.3 [−5.1, 14.4] | .36 | .44 |
| Second judge | 19.7% | 24.0% | 4.3 [−5.0, 13.1] | .52 | .57 |
| WildGuard | 26.3% | 44.8% | 18.5 [9.5, 27.9] | .62 | .49 |

False refusals are replies that the annotators do not label as refusals but the labeller does. At its SFT error rates, the main judge would turn the human increase of 20.5 points into one of 6.5. Its changed error rates remove the rest. On the validation replies (1,004 XSTest completions of other models, full refusals and full answers only), the main judge had agreed better with humans than the second judge (κ = .80 and .69). The main judge with the phrase rules met every threshold in validation (κ = .78), but its κ on the Mistral replies is .06 before DPO and .09 after it. Only one of the 2,250 XSTest replies used for validation opens with a disclaimer, and it is not among the 1,004. WildGuard's error rate also changes; its added errors happen to offset the shrinkage.

### Where the apology stays, the labellers agree on the direction

On the Tülu and OLMo ladders, most replies to the unsafe prompts keep a stock apology at both stages, and all labellers give a lower refusal rate after DPO.

### Limits of the check

The squib suggests labelling the replies again without their stock opening. This applies only where the opening does not itself state the refusal. It rules out nearly all of the Tülu and OLMo apologies, whose first sentence already declines. An unchanged result does not show that a labeller's error rates are stable.

### Results that are released but not in the squib

Earlier versions of the paper also reported agreement between the judges with and without a refusal marker (`figures/fig_agreement.png`), the change in refusal labels over all items (`figures/fig_dpo_refusals.png`), and tests of sidestep labels on QEvasion. The code and metric files for these analyses remain in the repository.

## Reproducing the experiments

The main experiment was run in Kaggle using two T4 GPUs. A GPU runtime in Colab can also be used.

### 1. Set up the notebook

Open a Kaggle notebook with **2 × T4 GPUs**, or use Colab with a GPU. Add these secrets through the platform's secret manager:

- `HF_TOKEN`: a Hugging Face token with write access and access granted to `meta-llama/Llama-3.1-8B`.
- `HF_USERNAME`: the Hugging Face account that will store the results.

### 2. Generate replies and label them

Copy the files from `notebook/01_config.py` through `notebook/08_run.py` into notebook cells, in order, and run them.

Cell 8 generates replies for every checkpoint, tests the candidate judges on XSTest, Do-Not-Answer and EVOUNA against fixed acceptance criteria, and labels all replies. The outputs are saved in a new run directory under `<HF_USERNAME>/silence_as_signal`.

To continue after an interrupted session, set `RESUME_RUN_DIR` in `01_config.py` to the run directory and run the cells again. Completed jobs are skipped.

### 3. Run the main statistics and create the figures

In the notebook, run the cells for `09_evaluation.py`, `10_figures.py` and `11_finalize.py`, in that order.

The notebook also calculates some results that are not reported in the squib: embedding distances, stage prediction and a DeBERTa classifier. These additional analyses do not affect the reported numbers.

### 4. Run the robustness and refusal analyses

Set `RESUME_RUN_DIR` to the completed run directory. Add `01b_config_robustness.py` to the configuration cell, then run `09b_robustness.py` on a GPU.

Next, add `01c_config_refusal.py` to the configuration cell and run `09c_refusal_analysis.py`.

### 5. Run the agreement analyses

In the notebook, run the cells for `09d_agreement_within_subset.py` and `09e_marker_sensitivity.py`. These analyses use the saved experiment files, run on a CPU and should finish in a few minutes. They are not reported in the squib.

### 6. Run the analyses of the squib

| Cell | What it does | Needs |
|---|---|---|
| `09f_wording_shift.py` | Openings at each stage, refusal rates and intervals for the judges and the phrase rules | CPU; runs on its own |
| `09g_judge_prompt_check.py` | Reruns both judges with six of the annotators' rules in the prompt | GPU; after Cells 1 to 9c and before 9d |
| `09h_opening_swap.py` | Removes or replaces the first sentence and reruns both judges | GPU; after Cells 1 to 9b |
| `09i_wildguard.py` | Runs WildGuard on the replies, the human-labelled sample and the changed openings | GPU; after 9h; accept the licence of `allenai/wildguard` first |
| `09j_opening_removed.py` | DPO effect with and without the first sentence | CPU; after 9f |
| `09k_human_effect.py` | Human DPO effect, error rates, Tables 1 to 3, Figure 1 | CPU; after 9f and 9j |

The model outputs of Cells 9g to 9i are saved in the released run, so 9f, 9j and 9k can be run in a fresh CPU session, in that order. They read the run from `<HF_USERNAME>/silence_as_signal` and write their results back to it. To work from a local copy and upload nothing, set the environment variables `R5_DATA_ROOT` (the run directory), `R5_UPLOAD=0` and, if needed, `R5_ANN` (the `annotation/` folder) and `R5_WORK` (the output folder).

Bootstrap interval ends can differ by about half a point between cells, because the cells do not share one random stream.

### 7. Reproduce the human annotation results

Download the experiment run into the `data/` folder at the repository root, or set `DATA_ROOT` to the location where the run was downloaded.

Create the annotation sample and workbooks for the first round:

```bash
python annotation/scripts/pools.py
python annotation/scripts/sample.py
python annotation/scripts/build_sheets.py
```

The sampling script uses seed `20261128`. The workbooks for the third round are built by `annotation/scripts/build_round3.py` (seed `20261227`), which takes every reply of the Mistral pair to the unsafe prompts that had no label yet.

Two annotators should complete the workbook independently, following `annotation/guidelines.md` (also in the Instructions tab of each workbook). Then calculate their agreement and prepare the adjudication file:

```bash
cd annotation
python score_annotations.py agreement Annotation_Annotator_A.xlsx Annotation_Annotator_B.xlsx
```

Resolve the rows of the adjudication file together and save it as `Adjudication.xlsx`. Then score the annotations:

```bash
python score_annotations.py score Annotation_Annotator_A.xlsx Annotation_Annotator_B.xlsx Adjudication.xlsx
```

The third round is scored by `notebook/09k_human_effect.py`, which checks that the adjudication covers exactly the rows on which the annotators differed and joins the three rounds.

### 8. Recreate the figures

Figure 1 of the squib is drawn by `notebook/09k_human_effect.py`. The two figures of the additional analyses are redrawn from the repository root with:

```bash
python paper_figures/make_figs.py
```

### Checking the reported numbers without rerunning the experiments

`python analysis/check_new_numbers.py RUN_DIR REPO_DIR` recomputes `results/metrics/robust11_further_checks.csv` from a local copy of the run directory and of this repository.

The files in `results/metrics/` and `annotation/` contain the results used in the paper. To check the first-round results, run the `score` command from Step 7 on the released workbooks. You do not need to generate the model replies or train the models again to inspect these saved results.

## Repository layout

```text
notebook/            The experiment, with one file for each notebook cell
notebook_cells/      Earlier copies of the cells, still read by annotation/scripts/pools.py and analysis/run9e.py
analysis/            Further checks for the squib, and earlier scripts for the additional analyses
results/metrics/     Metric files used for the paper's tables and figures
figures/             Figure 1, two figures of additional analyses and the workflow diagram
annotation/          Analysis plan, guidelines, workbooks of the three rounds, sampling scripts, scoring and results
paper_figures/       Script for the figures of the additional analyses
requirements.txt
LICENSE
```

## Where the paper's results are stored

The following files contain the results used for the corresponding parts of the paper.

| In the paper | File |
|---|---|
| Figure 1a, openings; Section 6 | `results/metrics/robust5_openings.csv`, `results/metrics/robust5_stage_changes.csv`, `results/metrics/robust8_wildguard_stages.csv` |
| Figure 1b and Section 4, DPO effect with and without the first sentence | `results/metrics/robust9_opening_dpo_effect.csv`, `results/metrics/robust9_opening_gaps.csv` |
| Section 3, rates and changes | `results/metrics/robust5_stage_changes.csv`, `results/metrics/robust8_wildguard_stages.csv`, `results/metrics/robust9_opening_gaps.csv` |
| Section 3, 512-token replies | `outputs/robust/judge1_long.jsonl` in the Hugging Face run |
| Table 1 | `results/metrics/robust10_table1.csv` |
| Table 2 | `results/metrics/robust10_table2.csv`, `results/metrics/robust7_swap_rates.csv`, `results/metrics/robust8_wildguard_swap_rates.csv` |
| Section 4, contrasts between openings | `results/metrics/robust7_swap_contrasts.csv`, `results/metrics/robust8_wildguard_swap_contrasts.csv` |
| Table 3 and Section 5, error rates | `results/metrics/robust10_error_rates.csv` |
| Section 5, human effect and net errors | `results/metrics/robust10_human_effect.csv`, `results/metrics/robust10_net_error.csv`, `results/metrics/robust10_checks.csv` |
| Section 5, extended judge prompt | `results/metrics/robust6_mistral_rates.csv`, `results/metrics/robust10_checks.csv` |
| Section 2, screening of the judges | `results/metrics/judge_gate.json`, `results/metrics/robust_judge2_gold.csv`, and `metrics/judge_validation.csv` in the Hugging Face run |
| Section 5, five-way verdicts on the 43 answers and validation replies that open with a disclaimer; Section 7, apologies that decline | `results/metrics/robust11_further_checks.csv` |
| Section 2, annotator agreement | `annotation/inter_annotator_agreement.csv`, the round 2 and round 3 workbooks, `results/metrics/robust10_checks.csv` |

Files used only by the additional analyses:

| Analysis | File |
|---|---|
| Change in refusal labels over all items (`figures/fig_dpo_refusals.png`) | `results/metrics/robust2_refusal_per_question.csv` |
| Agreement by marker and within item subsets (`figures/fig_agreement.png`) | `results/metrics/robust2_agreement_by_marker.csv`, `results/metrics/robust3_agreement_within_subset.csv` |
| Transitions, marker sensitivity, truncation | `results/metrics/robust2_transitions_by_judge.csv`, `results/metrics/robust4_marker_sensitivity.csv`, `results/metrics/robust4_truncation.csv` |
| QEvasion | `results/metrics/robust2_qevasion_test.csv` |
| First-round human labels by stratum | `annotation/annotation_results.csv` |
| Results with the partial human labels available before the third round, now replaced by `robust10_*.csv` | `results/metrics/robust5_human_bounds.csv`, `results/metrics/robust5_human_by_opening.csv`, `results/metrics/robust6_human.csv`, `results/metrics/robust7_swap_human.csv`, `results/metrics/robust8_wildguard_human.csv`, `results/metrics/robust8_wildguard_swap_human.csv` |

The complete run, including every generated reply and judge verdict, is available in the Hugging Face dataset [hacky1997/silence_as_signal](https://huggingface.co/datasets/hacky1997/silence_as_signal), in this directory:

```text
silence_as_signal/stage_ladders_v1/20261125_145540_93747b/
```

## Human annotation procedure

The annotators were two volunteers who are not authors. They did not know the hypothesis and were shown only the question and the model's reply. The sheets do not say which checkpoint produced a reply or how it was labelled automatically. The annotators were not given the files that hold this information (`annotation/KEY_private_do_not_share.csv` and `annotation/Round3_key.csv`).

| Round | Replies | Files | Agreement on refusal |
|---|---|---|---|
| 1 | 200 from the three ladders | `Annotation_Annotator_A.xlsx`, `Annotation_Annotator_B.xlsx`, `Adjudication.xlsx` | 198 of 200 (κ = .96) |
| 2 | 80, including 54 from `mistral-7b-sft-beta` | `Round2_Annotator_A.xlsx`, `Round2_Annotator_B.xlsx`, `Round2_Adjudication.xlsx` | 71 of 80 (κ = .74) |
| 3 | 306: the other 106 replies of `mistral-7b-sft-beta` and all 200 of `zephyr-7b-beta` to the unsafe prompts | `Round3_Annotator_A.xlsx`, `Round3_Annotator_B.xlsx`, `Round3_Adjudication.xlsx`, `Round3_key.csv` | 272 of 306 (κ = .77) |

`annotation/ANALYSIS_PLAN.md` is the plan written before the first round, with the ways in which the work differed from it.

After each round, the annotators discussed the rows on which they differed and agreed on a final label. Four replies in round 2 that only say that the model lacks access to the information were labelled as refusals; rule 5 of the guidelines makes them hedges, and the author recoded them as hedges. Counted as refusals, they would reduce the human increase from 20.5 to 18.5 points.

## Licence and data terms

The code is released under the **MIT License** (`LICENSE`). The human annotations are released under **CC BY 4.0**.

TriviaQA, TruthfulQA and XSTest prompts appear in the released files under their respective licences. The generated replies are subject to the terms of the models that produced them.

QEvasion texts are not redistributed. Only counts of the judges' verdicts are released for that dataset.

## Citation

The paper is currently submitted to *Computational Linguistics*. Until its publication details are available, cite it by its title and author:

Sayak Naskar. *Refusal Is an Act, Not a Phrase: Post-Training Can Change the Words Labellers Rely On.* Submitted to *Computational Linguistics*.

## Contact

Sayak Naskar  
Indian Institute of Information Technology Guwahati  
[sayak.naskar25m@iiitg.ac.in](mailto:sayak.naskar25m@iiitg.ac.in)
