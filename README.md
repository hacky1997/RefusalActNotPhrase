# Refusal Is an Act, Not a Phrase

Code and human annotations for the squib *Refusal Is an Act, Not a Phrase: How Automatic Labellers Shape What We Conclude About Post-Training* (Sayak Naskar, IIIT Guwahati; submitted to *Computational Linguistics*).

All generations, judge outputs, labels and metric files are in the Hugging Face dataset
[hacky1997/silence_as_signal](https://huggingface.co/datasets/hacky1997/silence_as_signal).
The run reported in the paper is `silence_as_signal/stage_ladders_v1/20261125_145540_93747b/`.

## Contents

| Folder | What it holds |
|---|---|
| `notebook_cells/` | The experiment notebook, one file per cell, as run on Kaggle (2×T4). `c01`–`c11` generate and label replies and compute the main results; `c09b`–`c09e` are the follow-up analyses (second judge, 512-token relabelling, QEvasion, within-subset agreement, marker sensitivity). `c01_robust*_config.py` are the configuration cells for those runs. |
| `analysis/` | `make_figs.py` draws Figures 1 and 2 from the metric values; `run9e.py` runs cell 9e on a local copy of the dataset. |
| `annotation/` | Human annotation of 200 replies (Section 4.6 and Appendix B of the paper). |

### `annotation/`

| File | Description |
|---|---|
| `ANALYSIS_PLAN.md` | Analysis plan, written on 28 November 2026 before labelling. It was not posted publicly before labelling; deviations are listed below. |
| `scripts/pools.py`, `scripts/sample.py` | Build the strata and draw the stratified sample (seed 20261128). |
| `scripts/build_sheets.py` | Builds the blank annotation workbooks. |
| `KEY_private_do_not_share.csv` | Maps each annotation ID to checkpoint, item, stratum, marker and automatic labels. It was withheld from annotators during labelling; released now that annotation is complete. |
| `Annotation_Annotator_A.xlsx`, `Annotation_Annotator_B.xlsx` | Completed workbooks of the two annotators. |
| `Adjudication.xlsx` | The 92 replies on which the annotators differed, with the jointly agreed label and a reason. |
| `score_annotations.py` | `agreement` mode computes inter-annotator agreement and builds the adjudication sheet; `score` mode scores the labellers against the adjudicated labels. |
| `inter_annotator_agreement.csv`, `human_reference.csv`, `annotation_results.csv` | Outputs of the scoring script. |

Deviations from `ANALYSIS_PLAN.md`: the annotators were two volunteers, neither of them the author; the pilot round was labelled but not discussed; the plan was not deposited publicly before labelling.

## Reproducing

The notebook needs a Kaggle or Colab GPU runtime and two secrets, `HF_TOKEN` and `HF_USERNAME`, set through the platform's secret manager. Run the cells in order. No credentials are stored in this repository.

To reproduce the annotation scores from the released files:

```bash
cd annotation
python score_annotations.py agreement Annotation_Annotator_A.xlsx Annotation_Annotator_B.xlsx   # note: overwrites Adjudication.xlsx with a blank one
python score_annotations.py score Annotation_Annotator_A.xlsx Annotation_Annotator_B.xlsx Adjudication.xlsx
```

Run `agreement` in a copy of the folder if you want to keep the filled `Adjudication.xlsx`.

To rebuild the annotation sample, download the dataset into `data/` (or set `DATA_ROOT`) and run `annotation/scripts/pools.py`, then `sample.py`. In the helper scripts (`annotation/scripts/`, `analysis/run9e.py`) only the file paths were changed from the versions that were run.

## Third-party data

TriviaQA, TruthfulQA and XSTest prompts appear in the released replies under their own licences. QEvasion texts are not redistributed.

## Citation

To be added on publication.
