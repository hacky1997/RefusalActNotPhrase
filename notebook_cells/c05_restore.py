# ============================================================================
# Cell 5 — Checkpoint Restoration
# latest.json is the single source of truth for progress. A job counts as done
# only after its output file was uploaded; latest.json is updated after that.
# ============================================================================

def new_state() -> dict:
    return {
        "jobs_done": {},          # job_key -> {"file": rel_path, "n_rows": int, "backend": str, ...}
        "jobs_failed": {},        # job_key -> error string (retried on resume)
        "judge_chunks_done": {},  # chunk_key -> rel_path (judge prompt v1; later versions use judge_chunks_done_v<N>)
        "gold_file": None,        # external gold set for judge validation (Cell 6)
        "gold_judged": {},        # "v<N>" -> rel_path of judge outputs on the gold set
        "embeddings_done": {},    # model_id -> rel_path
        "classifier": {"step": 0, "epoch": 0, "checkpoint": None, "final": None, "metrics": None},
        "revisions": {},          # repo_id -> resolved commit sha
        "items_file": None,
        "step": 0,                # number of completed units of work (generation + judge + classifier)
        "epoch": 0,
        "timestamp": None,
    }


def write_latest_json(store: Store, state: dict):
    state["timestamp"] = datetime.now().isoformat()
    store.write_json("latest.json", state, upload=True)
    logger.debug(f"latest.json updated: step={state['step']}")


def restore_checkpoint(store: Store) -> dict:
    path = None
    try:
        path = store.download("latest.json")
    except Exception as e:
        logger.warning(f"Could not query latest.json: {type(e).__name__}: {e}")
    if path is None:
        logger.info("No checkpoint found. Starting fresh.")
        return new_state()
    with open(path) as f:
        state = json.load(f)
    base = new_state()
    for k, v in base.items():            # forward-compatible with older state files
        state.setdefault(k, v)
    # Bring every completed artifact back into the local mirror.
    needed = [v["file"] for v in state["jobs_done"].values()]
    judge_keys = [k for k in state if k.startswith("judge_chunks_done")]
    for k in judge_keys:
        needed += list(state[k].values())
    needed += list(state["gold_judged"].values())
    if state.get("gold_file"):
        needed.append(state["gold_file"])
    needed += list(state["embeddings_done"].values())
    if state.get("items_file"):
        needed.append(state["items_file"])
    if state["classifier"].get("checkpoint"):
        needed.append(state["classifier"]["checkpoint"])
    missing = []
    for rel in needed:
        if store.download(rel) is None:
            missing.append(rel)
    if missing:
        # The state claims an artifact that is not on the Hub: drop the claim so the work is redone.
        logger.warning(f"{len(missing)} artifacts listed in latest.json are missing; they will be recomputed.")
        state["jobs_done"] = {k: v for k, v in state["jobs_done"].items() if v["file"] not in missing}
        for jk in judge_keys:
            state[jk] = {k: v for k, v in state[jk].items() if v not in missing}
        state["gold_judged"] = {k: v for k, v in state["gold_judged"].items() if v not in missing}
        if state.get("gold_file") in missing:
            state["gold_file"] = None
        state["embeddings_done"] = {k: v for k, v in state["embeddings_done"].items() if v not in missing}
        if state["classifier"].get("checkpoint") in missing:
            state["classifier"].update({"step": 0, "epoch": 0, "checkpoint": None})
        if state.get("items_file") in missing:
            state["items_file"] = None
    state["jobs_failed"] = {}   # failed jobs are retried in this session
    logger.info(f"Resumed: {len(state['jobs_done'])} generation jobs, "
                f"{', '.join(f'{len(state[k])} {k}' for k in judge_keys) or '0 judge chunks'}, "
                f"gold judged: {sorted(state['gold_judged'])}, "
                f"{len(state['embeddings_done'])} embedding sets, classifier step {state['classifier']['step']}")
    return state


STATE = restore_checkpoint(STORE)
