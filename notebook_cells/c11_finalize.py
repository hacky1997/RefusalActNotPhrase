# ============================================================================
# Cell 11 — Final Artifact Upload and Completion
# The completion signal is emitted only when every job succeeded and every artifact is on the Hub.
# ============================================================================

def upload_artifacts(state):
    # RESOLUTION: this study trains no generation model. checkpoints/final/ holds the DeBERTa classifier
    # when annotations exist; otherwise a manifest pinning every evaluated checkpoint revision.
    if not (state["classifier"].get("final")):
        manifest = {"note": "No model was trained in this run; this manifest pins the evaluated checkpoints.",
                    "revisions": state["revisions"], "dtype": DTYPE, "backend": INFERENCE_BACKEND,
                    "jobs_backends": {k: v["backend"] for k, v in state["jobs_done"].items()}}
        STORE.write_json("checkpoints/final/manifest.json", manifest)
    required = ["metrics/summary.json", "metrics/ar_profiles.csv", "metrics/h1_stuart_maxwell.csv",
                "metrics/h2_permutation.csv", "metrics/h3_stage_vs_recipe.csv", "metrics/h4_lolo.csv",
                "metrics/table2.csv", "outputs/labels.csv.gz", "latest.json"] + FIGURES
    required.append(state["classifier"]["final"] if state["classifier"].get("final")
                    else "checkpoints/final/manifest.json")
    listed = set(API.list_repo_files(HF_REPO_ID, repo_type="dataset"))
    missing = [r for r in required if STORE.repo_path(r) not in listed]
    return missing


def finalize_run(state):
    missing = upload_artifacts(state)
    expected_jobs = sum(len(generation_jobs_for(c)) for c in ALL_CHECKPOINTS)
    gen_done = sum(1 for v in state["jobs_done"].values() if v["dtype"] == DTYPE)
    problems = []
    if missing:
        problems.append(f"artifacts missing on Hub: {missing}")
    if FAILED_JOBS:
        problems.append(f"{len(FAILED_JOBS)} failed jobs")
    if gen_done < expected_jobs:
        problems.append(f"generation jobs {gen_done}/{expected_jobs}")
    status = "completed" if not problems else "incomplete"
    extra = {"timestamp_end": datetime.now().isoformat() if status == "completed" else None,
             "latest_checkpoint_step": state["step"], "labels_validated": LABELS_VALIDATED,
             "problems": problems, "precision_pending": state.get("precision_pending", {})}
    write_run_metadata(STORE, status, extra=extra, base=RUN_META)
    if status != "completed":
        logger.error(f"Run NOT complete: {problems}. Set RESUME_RUN_DIR = '{RUN_DIR}' and re-run to continue.")
        return False
    with open(STORE.local("DONE"), "w") as f:
        f.write(datetime.now().isoformat())
    STORE.upload("DONE")
    logger.info(f"Run {RUN_DIR.rsplit('_', 1)[-1]} completed successfully. All artifacts persisted.")
    return True


COMPLETED = finalize_run(STATE)
print(f"Artifacts: https://huggingface.co/datasets/{HF_REPO_ID}/tree/main/{RUN_DIR}")
if not LABELS_VALIDATED:
    print("NOTE: the judge did not pass the gold-set gate (metrics/judge_gate.json), so labels are PROVISIONAL. "
          "Revise the judge (add a candidate to JUDGE_CANDIDATES), or annotate outputs/annotation/annotation_sheet.csv, "
          "set ANNOTATION_FILE_IN_REPO and RESUME_RUN_DIR, and re-run.")
if STATE.get("precision_pending"):
    print("NOTE: bf16 precision checks for some checkpoints were exported to outputs/precision_pending/ "
          "for a run on a bf16-capable GPU.")
