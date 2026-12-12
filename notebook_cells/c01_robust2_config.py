# ---------------------------------------------- refusal-focused checks (Cell 9c) ---
# Primary quantity: explicit refusals per question (depends only on the refusal label, which both judges
# reproduce), split by item subset; transition tables for both judges; judge agreement by surface marker;
# QEvasion test split re-scored with its three annotators' labels.
ROBUST2_ENABLE = True
ROBUST2_KAPPA_BOOT = 500               # bootstrap resamples for agreement CIs
ROBUST2_FIG_NAME = "robust_refusal_per_question.png"
ROBUST2_QEV_TEST_JOB = "qevasion_test"  # job-key suffix for the QEvasion test-split judge runs
