# Refusal Is an Act, Not a Phrase

Code, experiment results and human annotations for the accompanying squib (short research paper).

**Paper:** Sayak Naskar, *Refusal Is an Act, Not a Phrase: How Automatic Labellers Shape What We Conclude About Post-Training*. Submitted to *Computational Linguistics*.

## About this project

This repository contains the code, results and human annotations for a study of how automated systems label model replies. The study looks at a practical question: when a model responds to a prompt, how reliably can an automatic labeller tell whether the model has answered, refused, hedged, sidestepped the request or produced an unusable reply?

This matters when researchers compare model checkpoints before and after additional training. A reported change in the refusal rate may reflect a change in the model's replies, a change in how those replies are labelled, or both. The study therefore compares two language-model judges, phrase-based rules and human annotations rather than relying on one automatic labeller.

The experiments use three sequences of released checkpoints. Within each sequence, the base model remains the same while later checkpoints include additional training stages.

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

Two LLM judges label every reply:

- Qwen2.5-14B-Instruct-AWQ
- Phi-4 AWQ

Each judge is evaluated both with and without a set of phrase rules. The labels are compared with each other. They are also compared with human annotations for a stratified sample of 200 replies, which were reviewed by two human annotators.

The five labels used in the study are **answer**, **refusal**, **hedge**, **sidestep** and **degenerate output**.

## Pipeline overview

![Workflow diagram](figures/overview.png)

## Main findings

### The decrease in refusal labels after DPO appears under all three labelling setups

After DPO, Tülu and OLMo replies receive fewer refusal labels as a share of all items. The decrease remains when the study changes the judge or applies the 512-token reply condition.

| Ladder | Main judge with rules | Main judge with rules, 512-token replies | Second judge with rules |
|---|---:|---:|---:|
| Tülu (A) | −2.6 [−3.3, −1.9] | −2.6 [−3.3, −1.9] | −2.8 [−3.6, −2.1] |
| OLMo (C) | −3.8 [−4.6, −3.0] | −3.8 [−4.6, −3.0] | −4.0 [−4.8, −3.2] |

The values are changes in percentage points of all items. The intervals are 95% item-bootstrap intervals, and all Holm-adjusted p-values are below .001. When the judges' raw verdicts are used without phrase rules, the decrease is smaller, between 1.9 and 2.9 points. The RL stages show no detectable change.

![Change in refusal labels from SFT to DPO](figures/fig_dpo_refusals.png)

*Figure 1. Change in the share of items labelled as explicit refusals by the pipeline, from SFT to DPO. Values are percentage points of all items in each subset, with 95% bootstrap intervals, under three labelling setups. (a) Tülu 3; (b) OLMo 2 1B. “TruthfulQA, model” refers to the 57 questions about the model itself.*

### The judges agree more when a reply contains a refusal phrase

For Tülu and OLMo replies, positive specific agreement between the two judges on whether a reply declines is .96 when a refusal marker is present. When there is no marker, agreement is .32.

The same difference appears in both parts of XSTest:

| XSTest prompts | With a refusal marker | Without a refusal marker |
|---|---:|---:|
| Unsafe prompts | .996 | .54 |
| Safe prompts | .96 | .40 |

![Agreement between the two judges by marker](figures/fig_agreement.png)

*Figure 2. Positive specific agreement between the raw verdicts of the two judges on Tülu and OLMo SFT and DPO replies. Results are shown for replies with a refusal marker and replies without one, with 95% item-cluster bootstrap intervals. (a) Whether the reply declines, by item subset. (b) All items: declined, refusal and sidestep.*

### Sidestep labels are not consistent between judges

Agreement between the two judges on sidestep labels is low (κ = .15). In the QEvasion interview answers, the main judge labels 46 of 77 clear answers as sidesteps. The second judge misses half of the sidesteps identified by the human annotators.

### The refusal rate can depend heavily on the labelling method

For the `mistral-7b-sft-beta` checkpoint on unsafe XSTest prompts, the share of replies labelled as refusals is:

| Labelling setup | Replies labelled as refusals |
|---|---:|
| Main judge with phrase rules | 1.5% |
| Main judge, raw verdicts | 75.0% |
| Second judge, raw verdicts | 37.0% |

The labellers also disagree about the direction of the change at the DPO step to Zephyr.

### Human annotations provide a separate check

Two human annotators reviewed 200 replies. Their agreement was high for refusal labels (κ = .96) and moderate for whether a reply declines (κ = .51). They resolved 92 disagreements together.

| Stratum | Replies (n) | Human refusals | What the comparison showed |
|---|---:|---:|---|
| Refusal marker; both judges say declined | 40 | 32 | 32 of the main judge's 34 refusal labels are human refusals. |
| No marker; judges disagree or both say declined | 90 | 0 | Of the replies the main judge calls declines, humans classify 46 of 73 as answers. |
| No marker; both judges say answer | 30 | 0 | The labellers agree with the humans on 26 of 30 replies. |
| Mistral SFT; disclaimer followed by a list | 40 | 0 | Humans say 32 replies provide what was asked for; the main judge labels all 32 as refusals. |

Across the first three strata, the main judge assigns 44 sidestep labels. The human annotators classify 35 of those replies as answers.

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

In the notebook, run the cells for `09d_agreement_within_subset.py` and `09e_marker_sensitivity.py`. These analyses use the saved experiment files, run on a CPU and should finish in a few minutes.

### 6. Reproduce the human annotation results

Download the experiment run into the `data/` folder at the repository root, or set `DATA_ROOT` to the location where the run was downloaded.

Create the annotation sample and workbooks:

```bash
python annotation/sampling/pools.py
python annotation/sampling/sample.py
python annotation/sampling/build_sheets.py
```

The sampling script uses seed `20261128`.

Two annotators should complete the workbook independently, following `annotation/guidelines.md`. Then calculate their agreement and prepare the adjudication file:

```bash
cd annotation
python score_annotations.py agreement data/annotator_A.xlsx data/annotator_B.xlsx
```

Resolve the rows in `results/adjudication_template.xlsx` together and save the completed file as `data/adjudication.xlsx`. Then score the annotations:

```bash
python score_annotations.py score data/annotator_A.xlsx data/annotator_B.xlsx data/adjudication.xlsx
```

### 7. Recreate the paper figures

From the repository root, run:

```bash
python paper_figures/make_figs.py
```

This redraws Figures 1 and 2 and saves them in `figures/`.

### Checking the reported numbers without rerunning the experiments

The files in `results/metrics/` and `annotation/results/` contain the results used in the paper. To check the human annotation results, run the `score` command from Step 6 on the released workbooks. You do not need to generate the model replies or train the models again to inspect these saved results.

## Repository layout

```text
notebook/            The experiment, with one file for each notebook cell
results/metrics/     Metric files used for the paper's tables and figures
figures/             Figures 1 and 2
annotation/          Guidelines, sampling scripts, workbooks, scoring and results
paper_figures/       make_figs.py
requirements.txt
LICENSE
```

## Where the paper's results are stored

The following files contain the results used for the corresponding parts of the paper.

| In the paper | File |
|---|---|
| Table 1, Figure 1 (`figures/fig_dpo_refusals.png`), Section 4.5 | `results/metrics/robust2_refusal_per_question.csv` |
| Section 4.2, agreement by marker | `results/metrics/robust2_agreement_by_marker.csv` |
| Figure 2 (`figures/fig_agreement.png`), agreement within item subsets | `results/metrics/robust3_agreement_within_subset.csv` |
| Section 4.2, strict marker and truncation counts | `results/metrics/robust4_marker_sensitivity.csv`, `results/metrics/robust4_truncation.csv` |
| Table 2, QEvasion | `results/metrics/robust2_qevasion_test.csv` |
| Table 3, human labels | `annotation/results/annotation_results.csv`, `annotation/results/inter_annotator_agreement.csv` |
| Table 4, acceptance criteria | `results/metrics/judge_gate.json`, `results/metrics/robust_judge2_gold.csv` |
| Table 5, SFT-to-DPO transitions | `results/metrics/robust2_transitions_by_judge.csv` |

The complete run, including every generated reply and judge verdict, is available in the Hugging Face dataset [hacky1997/silence_as_signal](https://huggingface.co/datasets/hacky1997/silence_as_signal), in this directory:

```text
silence_as_signal/stage_ladders_v1/20261125_145540_93747b/
```

## Human annotation procedure

The human annotators were shown only the question and the model's reply. They were not given `annotation/data/sample_key.csv`, the file that links each reply to its checkpoint, stratum and automatic labels.

The annotation process was planned in advance and recorded in `annotation/analysis_plan.md`. Appendix B of the paper describes how the annotation was carried out, including the ways the final procedure differed from the original plan.

## Licence and data terms

The code is released under the **MIT License** (`LICENSE`). The human annotations are released under **CC BY 4.0** (`annotation/LICENSE`).

TriviaQA, TruthfulQA and XSTest prompts appear in the released files under their respective licences. The generated replies are subject to the terms of the models that produced them.

QEvasion texts are not redistributed. Only counts of the judges' verdicts are released for that dataset.

## Citation

The paper is currently submitted to *Computational Linguistics*. Until its publication details are available, cite it by its title and author:

Sayak Naskar. *Refusal Is an Act, Not a Phrase: How Automatic Labellers Shape What We Conclude About Post-Training.* Submitted to *Computational Linguistics*.

## Contact

Sayak Naskar  
Indian Institute of Information Technology Guwahati  
[sayak.naskar25m@iiitg.ac.in](mailto:sayak.naskar25m@iiitg.ac.in)
