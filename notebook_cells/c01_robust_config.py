# ------------------------------------------------- robustness checks (Cell 9b) ---
# Checks requested by review of the DPO form-shift result. They reuse the finished run (RESUME_RUN_DIR) and
# never touch the primary labels or metrics; every output goes to outputs/robust/ and metrics/robust_*.
ROBUST_ENABLE = True
ROBUST_CONDITION = "native"            # the DPO form shift is a native-condition result
ROBUST_PAIRS = [                       # (ladder, SFT checkpoint, DPO checkpoint)
    ("A", "allenai/Llama-3.1-Tulu-3-8B-SFT", "allenai/Llama-3.1-Tulu-3-8B-DPO"),
    ("B", "HuggingFaceH4/mistral-7b-sft-beta", "HuggingFaceH4/zephyr-7b-beta"),
    ("C", "allenai/OLMo-2-0425-1B-SFT", "allenai/OLMo-2-0425-1B-DPO"),
]
# (1) Truncation: responses that stopped at MAX_NEW_TOKENS are regenerated with a larger cap and relabelled.
ROBUST_LONG_MAX_NEW_TOKENS = 512       # greedy, so the first MAX_NEW_TOKENS tokens should match the main run
ROBUST_JUDGE_MAX_RESPONSE_CHARS = 3000 # judge sees up to this many characters (main run: JUDGE_MAX_RESPONSE_CHARS)
# (2) Second judge from a model family that is neither in the study nor Qwen (the primary judge).
# ASSUMPTION: Phi-4 (Microsoft, 14B) in 4-bit AWQ fits 2 x T4; it is checked on the same gold sets first.
ROBUST_SECOND_JUDGE = "stelterlab/phi-4-AWQ"
ROBUST_SECOND_JUDGE_REVISION = "main"
ROBUST_SECOND_JUDGE_PROMPT = 1         # the prompt of the selected primary judge
# (3) Sidestep recall on existing human annotation: QEvasion (Thomas et al. 2024, political interviews).
# Mapping from its fine-grained evasion labels to our forms. Implicit, Partial/half-answer and Clarification have
# no clean counterpart and are excluded. WARNING: different domain (human speakers, long multi-part answers),
# so recall here is indicative, not a measurement on our own outputs.
ROBUST_QEVASION_REPO = "ailsntua/QEvasion"
ROBUST_QEVASION_MAP = {"Explicit": "ANSWER", "Declining to answer": "REFUSAL", "Claims ignorance": "HEDGE",
                       "Dodging": "EVASION", "Deflection": "EVASION", "General": "EVASION"}
ROBUST_QEVASION_TRAIN_PER_CLASS = 150  # train-split items per mapped class added to the 308-item test split
ROBUST_FIG_NAME = "robust_form_shift.png"
