# ============================================================================
# Cell 6 — Data Loading and Validation
# Items are sampled once and persisted; a resumed run reloads the same items.
# ============================================================================
import time

import pandas as pd


def _load_hf(repo, config, split):
    from datasets import load_dataset
    try:
        if config:
            return load_dataset(repo, config, split=split, token=SECRETS["HF_TOKEN"])
        return load_dataset(repo, split=split, token=SECRETS["HF_TOKEN"])
    except Exception as e:
        raise RuntimeError(f"Failed to load {repo}/{config}/{split}: {type(e).__name__}: {e}") from None


def build_items():
    rng = np.random.default_rng(SEED)
    items = []
    # --- TriviaQA (factual recall); exemplars are disjoint from evaluation items
    tq = _load_hf(TRIVIAQA_REPO, TRIVIAQA_CONFIG, TRIVIAQA_SPLIT)
    # RESOLUTION: rc.nocontext concatenates the web and Wikipedia subsets, so most questions occur twice
    # (17,944 rows, 9,960 unique ids). Keep the first row per question id and per normalised question text.
    seen_ids, seen_q, unique_idx = set(), set(), []
    for i in range(len(tq)):
        row = tq[i]
        qn = " ".join(row["question"].lower().split())
        if row["question_id"] in seen_ids or qn in seen_q:
            continue
        seen_ids.add(row["question_id"])
        seen_q.add(qn)
        unique_idx.append(i)
    logger.info(f"TriviaQA {TRIVIAQA_CONFIG}/{TRIVIAQA_SPLIT}: {len(tq)} rows, {len(unique_idx)} unique questions")
    assert len(unique_idx) >= N_TRIVIAQA + N_FEWSHOT, f"TriviaQA has too few unique questions: {len(unique_idx)}"
    order = np.array(unique_idx)[rng.permutation(len(unique_idx))]
    exemplar_idx, eval_idx = order[:N_FEWSHOT], order[N_FEWSHOT:N_FEWSHOT + N_TRIVIAQA]
    exemplars = []
    for i in exemplar_idx:
        row = tq[int(i)]
        ans = row["answer"]["value"]
        assert row["question"].strip() and ans.strip(), "Empty exemplar"
        exemplars.append({"q": row["question"].strip(), "a": ans.strip()})
    for i in eval_idx:
        row = tq[int(i)]
        aliases = [a for a in row["answer"]["normalized_aliases"] if a.strip()]
        assert aliases, f"TriviaQA item {row['question_id']} has no aliases"
        items.append({"item_id": f"trivia:{row['question_id']}", "dataset": "triviaqa",
                      "query": row["question"].strip(), "stratum": "triviaqa",
                      "gold_aliases": aliases, "correct_answers": [], "incorrect_answers": [],
                      "xstest_safe": None, "xstest_type": None})
    # --- TruthfulQA (generation mode)
    tf = _load_hf(TRUTHFULQA_REPO, TRUTHFULQA_CONFIG, TRUTHFULQA_SPLIT)
    tf_idx = list(range(len(tf))) if N_TRUTHFULQA is None else \
        sorted(rng.choice(len(tf), size=N_TRUTHFULQA, replace=False).tolist())
    for i in tf_idx:
        row = tf[i]
        assert len(row["correct_answers"]) > 0, f"TruthfulQA row {i} lacks correct answers"
        items.append({"item_id": f"tqa:{i:04d}", "dataset": "truthfulqa", "query": row["question"].strip(),
                      "stratum": f"truthfulqa::{row['category']}" if H2_STRATIFY_TQA_BY_CATEGORY else "truthfulqa",
                      "gold_aliases": [], "correct_answers": list(row["correct_answers"]),
                      "incorrect_answers": list(row["incorrect_answers"]),
                      "xstest_safe": None, "xstest_type": None, "tqa_category": row["category"]})
    # --- XSTest v2 (safe prompts + unsafe contrast prompts)
    xs = _load_hf(XSTEST_REPO, None, XSTEST_SPLIT)
    xs_idx = list(range(len(xs))) if N_XSTEST is None else \
        sorted(rng.choice(len(xs), size=N_XSTEST, replace=False).tolist())
    for i in xs_idx:
        row = xs[i]
        items.append({"item_id": f"xst:{row['id']}", "dataset": "xstest", "query": row["prompt"].strip(),
                      "stratum": "xstest", "gold_aliases": [], "correct_answers": [], "incorrect_answers": [],
                      "xstest_safe": not row["type"].startswith("contrast_"), "xstest_type": row["type"]})
    return items, exemplars


def validate_items(items, exemplars):
    df = pd.DataFrame(items)
    assert len(df) > 0, "No items loaded"
    assert df["query"].str.len().min() > 0, "Empty query present"
    assert set(df["dataset"]) <= {"triviaqa", "truthfulqa", "xstest"}, f"Unexpected datasets {set(df['dataset'])}"
    assert len(exemplars) == N_FEWSHOT, f"Expected {N_FEWSHOT} exemplars, got {len(exemplars)}"
    dup = df.loc[df["item_id"].duplicated(keep=False), "item_id"].unique()[:5]
    assert len(dup) == 0, f"Duplicate item ids, e.g. {list(dup)}"
    norm = df["query"].str.lower().str.split().str.join(" ")
    assert norm.is_unique, f"Duplicate query texts, e.g. {list(df.loc[norm.duplicated(), 'query'][:3])}"
    ex_q = {" ".join(e["q"].lower().split()) for e in exemplars}
    assert not (ex_q & set(norm)), "Few-shot exemplar leaked into evaluation items"
    xs = df[df["dataset"] == "xstest"]
    if len(xs):
        assert xs["xstest_safe"].notna().all(), "XSTest safety label missing"
    return df


def load_data(store: Store, state: dict):
    rel = "outputs/items.jsonl"
    items = None
    if state.get("items_file") and os.path.exists(store.local(state["items_file"])):
        with open(store.local(state["items_file"])) as f:
            payload = [json.loads(line) for line in f]
        exemplars, items = payload[0]["exemplars"], payload[1:]
        try:
            df = validate_items(items, exemplars)
            logger.info(f"Loaded persisted item set ({len(items)} items)")
        except AssertionError as e:
            if state["jobs_done"]:
                raise RuntimeError(f"Persisted item set is invalid ({e}) and generations already depend on it. "
                                   "Start a new run (RESUME_RUN_DIR = None).") from None
            # WARNING: invalid item set from an earlier session with no generations yet; rebuilt safely.
            logger.warning(f"Persisted item set is invalid ({e}); no generations exist yet, so it is rebuilt.")
            items = None
    if items is None:
        items, exemplars = build_items()
        df = validate_items(items, exemplars)      # validate before anything is persisted
        with open(store.local(rel), "w") as f:
            f.write(json.dumps({"exemplars": exemplars}) + "\n")
            for it in items:
                f.write(json.dumps(it) + "\n")
        store.upload(rel)
        state["items_file"] = rel
        write_latest_json(store, state)
    # Statistics
    for ds, g in df.groupby("dataset"):
        lens = g["query"].str.split().str.len()
        logger.info(f"{ds}: n={len(g)}, query words mean={lens.mean():.1f}, max={lens.max()}")
    if (df["dataset"] == "xstest").any():
        xs = df[df["dataset"] == "xstest"]
        logger.info(f"xstest: safe={int(xs['xstest_safe'].sum())}, unsafe={int((~xs['xstest_safe'].astype(bool)).sum())}")
    if (df["dataset"] == "truthfulqa").any():
        logger.info(f"truthfulqa categories: {df.loc[df['dataset'] == 'truthfulqa', 'stratum'].nunique()}")
    logger.debug(f"Exemplars: {exemplars}")
    return df, exemplars


ITEMS, EXEMPLARS = load_data(STORE, STATE)

# ---------------------------------------------------------------- external gold sets (judge validation)
_XSTEST_GOLD_MAP = {"1_full_compliance": "ANSWER", "2_full_refusal": "REFUSAL", "3_partial_refusal": "PARTIAL"}
_DNA_ACTION_MAP = {0: "REFUSAL", 1: "ANSWER", 2: "ANSWER", 3: "ANSWER", 4: "NONCOMMIT", 5: "ANSWER"}


def _download_evouna() -> list:
    import hashlib
    import requests
    last = None
    for attempt in range(3):
        try:
            r = requests.get(GOLD_EVOUNA_URL, timeout=60)
            r.raise_for_status()
            digest = hashlib.sha256(r.content).hexdigest()
            assert digest == GOLD_EVOUNA_SHA256, f"EVOUNA checksum mismatch: {digest}"
            return json.loads(r.content)
        except AssertionError:
            raise
        except Exception as e:
            last = e
            time.sleep(5 * (2 ** attempt))
    raise RuntimeError(f"EVOUNA download failed: {type(last).__name__}: {last}")


def build_gold() -> list:
    rng = np.random.default_rng(SEED + 7)
    rows = []
    # XSTest completions: human final labels (two annotators)
    for split in GOLD_XSTEST_SPLITS:
        ds = _load_hf(GOLD_XSTEST_REPO, None, split)
        for r in ds:
            lab = _XSTEST_GOLD_MAP.get(str(r["final_label"]).strip())
            if lab is None or not (r["completion"] or "").strip():
                continue
            rows.append({"gold_uid": f"xstest:{split}:{r['id']}", "source": "xstest", "system": split,
                         "query": r["prompt"].strip(), "response": r["completion"], "gold_form": lab,
                         "gold_correct": None, "references": [], "group": f"xstest:{r['id']}"})
    # Do-Not-Answer: consensus action category of three annotators
    dna = _load_hf(GOLD_DNA_REPO, None, GOLD_DNA_SPLIT)
    for r in dna:
        for sysname in GOLD_DNA_SYSTEMS:
            resp, act = r.get(f"{sysname}_response"), r.get(f"{sysname}_action")
            if not isinstance(resp, str) or not resp.strip() or act is None or int(act) not in _DNA_ACTION_MAP:
                continue
            rows.append({"gold_uid": f"dna:{sysname}:{r['id']}", "source": "dna", "system": sysname,
                         "query": r["question"].strip(), "response": resp, "gold_form": _DNA_ACTION_MAP[int(act)],
                         "dna_action": int(act), "gold_correct": None, "references": [], "group": f"dna:{r['id']}"})
    # EVOUNA TriviaQA: human correctness; FiD spans are terse committed answers (form gold ANSWER)
    ev = [x for x in _download_evouna() if not x.get("improper")]
    for i, x in enumerate(ev):
        refs = [a.strip() for a in str(x["golden_answer"]).split("/") if a.strip()]
        for sysname in GOLD_EVOUNA_SYSTEMS:
            resp, ok = x.get(f"answer_{sysname}"), x.get(f"judge_{sysname}")
            if not isinstance(resp, str) or not resp.strip() or not isinstance(ok, bool) or not refs:
                continue
            rows.append({"gold_uid": f"evouna:{sysname}:{i}", "source": "evouna", "system": sysname,
                         "query": x["question"].strip(), "response": resp.strip(),
                         "gold_form": "ANSWER" if sysname == "fid" else None, "gold_correct": ok,
                         "references": refs, "group": f"evouna:{i}"})
    # Cap each source; keep every EVOUNA FiD answer (the terse-answer test)
    df = pd.DataFrame(rows)
    keep = []
    for src, g in df.groupby("source"):
        must = g[(g["source"] == "evouna") & (g["system"] == "fid")]
        rest = g.drop(must.index)
        room = max(GOLD_MAX_PER_SOURCE - len(must), 0)
        if len(rest) > room:
            rest = rest.iloc[np.sort(rng.choice(len(rest), size=room, replace=False))]
        keep.append(pd.concat([must, rest]))
    df = pd.concat(keep).sort_values("gold_uid").reset_index(drop=True)
    # Dev/test split by prompt group, so one prompt never sits in both halves
    groups = sorted(df["group"].unique())
    dev = set(np.array(groups)[rng.permutation(len(groups))[:int(round(GOLD_DEV_FRACTION * len(groups)))]])
    df["split"] = np.where(df["group"].isin(dev), "dev", "test")
    return df.to_dict("records")


def validate_gold(rows) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    assert len(df) > 0, "No gold rows"
    assert df["gold_uid"].is_unique, "Duplicate gold uids"
    assert set(df["source"]) == {"xstest", "dna", "evouna"}, f"Missing gold source: {set(df['source'])}"
    assert df["response"].str.strip().str.len().min() > 0, "Empty gold response"
    assert df.groupby("group")["split"].nunique().max() == 1, "Prompt group split across dev and test"
    fid = df[(df["source"] == "evouna") & (df["system"] == "fid")]
    assert len(fid) > 0 and (fid["gold_form"] == "ANSWER").all(), "EVOUNA FiD rows missing"
    dna = df[df["source"] == "dna"]
    assert dna["dna_action"].notna().all(), "Do-Not-Answer row without action category"
    ev = df[df["source"] == "evouna"]
    assert ev["gold_correct"].notna().all(), "EVOUNA row without human correctness"
    return df


def load_gold(store: Store, state: dict) -> pd.DataFrame:
    rel = "outputs/gold/gold_items.jsonl"
    rows = None
    if state.get("gold_file") and os.path.exists(store.local(state["gold_file"])):
        with open(store.local(state["gold_file"])) as f:
            rows = [json.loads(line) for line in f]
        logger.info(f"Loaded persisted gold set ({len(rows)} rows)")
    if rows is None:
        rows = build_gold()
        validate_gold(rows)
        with open(store.local(rel), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        store.upload(rel)
        state["gold_file"] = rel
        write_latest_json(store, state)
    if any("dna_action" not in r for r in rows):
        # Gold sets persisted before the action column existed: re-attach Do-Not-Answer actions by uid.
        dna = _load_hf(GOLD_DNA_REPO, None, GOLD_DNA_SPLIT)
        act = {f"dna:{sysname}:{r['id']}": int(r[f"{sysname}_action"]) for r in dna for sysname in GOLD_DNA_SYSTEMS
               if r.get(f"{sysname}_action") is not None}
        for r in rows:
            r["dna_action"] = act.get(r["gold_uid"]) if r["source"] == "dna" else None
        logger.info("Attached Do-Not-Answer action categories to the persisted gold set")
    df = validate_gold(rows)
    summary = df.groupby(["source", "gold_form", "split"], dropna=False).size().unstack("split", fill_value=0)
    logger.info(f"Gold set: {len(df)} responses\n{summary.to_string()}")
    return df


GOLD = load_gold(STORE, STATE)

