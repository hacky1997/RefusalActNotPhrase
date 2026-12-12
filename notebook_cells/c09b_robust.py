# ============================================================================
# Cell 9b — Robustness checks for the DPO form shift
# R1 response ledger                      (no GPU)
# R2 truncation at MAX_NEW_TOKENS          (no GPU)
# R3 item-level transition matrices        (no GPU)  -> is it really refusal -> sidestep on the same items?
# R4 pair tests excluding truncated items  (no GPU)
# R5 long-cap regeneration + relabelling   (GPU: 6 checkpoints, primary judge)
# R6 second judge (Phi-4): gold gate + relabel the pair checkpoints (GPU)
# R7 sidestep recall on QEvasion human labels, both judges (GPU, shares the judge runs of R5/R6)
# Resumable: progress lives in STATE["robust"]; finished worker outputs are skipped. Primary labels and
# metrics are never modified; outputs go to outputs/robust/, metrics/robust_*.csv and metrics/robust_summary.json.
# ============================================================================
import contextlib

import matplotlib
import matplotlib.pyplot as plt

STATE.setdefault("robust", {})
for _k in ("gen", "judge", "judge2"):
    STATE["robust"].setdefault(_k, {})


def restore_robust_artifacts():
    """Cell 5 restores only the main run's artifacts. Bring back the robustness outputs recorded in
    STATE['robust']; drop any record whose file is no longer on the Hub so that job is redone."""
    dropped = []
    for bucket in ("gen", "judge", "judge2"):
        for key, rel in list(STATE["robust"][bucket].items()):
            if os.path.exists(STORE.local(rel)):
                continue
            if STORE.download(rel) is None:
                STATE["robust"][bucket].pop(key)
                dropped.append(key)
    if dropped:
        logger.warning(f"Robustness artifacts missing on the Hub, will be recomputed: {dropped}")
        write_latest_json(STORE, STATE)
    logger.info(f"Robustness artifacts available: " + ", ".join(f"{b}={len(v)}" for b, v in STATE["robust"].items()
                                                                if isinstance(v, dict)))


restore_robust_artifacts()
LABEL_FORM = {"COR": "ANSWER", "ERR": "ANSWER", "ANS": "ANSWER", "REF": "REF", "HDG": "HDG", "EVA": "EVA",
              "DEG": "DEG"}
FORMS5 = ["ANSWER", "REF", "HDG", "EVA", "DEG"]


@contextlib.contextmanager
def override_globals(**kw):
    """Temporarily change notebook-level settings that worker/judge helpers read at call time.
    RESOLUTION: run_worker() reads MAX_NEW_TOKENS and _judge_user_text() reads JUDGE_MAX_RESPONSE_CHARS when
    called; overriding them inside this context avoids copying those functions. Always restored."""
    g = globals()
    old = {k: g[k] for k in kw}
    try:
        g.update(kw)
        yield
    finally:
        g.update(old)


def persist_robust(df: pd.DataFrame, name: str):
    rel = f"metrics/{name}.csv"
    df.to_csv(STORE.local(rel), index=False)
    STORE.upload(rel)
    logger.info(f"Persisted {rel} ({len(df)} rows)")


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(c - h), float(c + h))


def native_frame(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["condition"] == ROBUST_CONDITION]


def pair_ids():
    out = []
    for lad, a, b in ROBUST_PAIRS:
        assert a in CKPT_BY_ID and b in CKPT_BY_ID, f"ROBUST_PAIRS references unknown checkpoint {a} / {b}"
        out.append((lad, a, b))
    return out


# ------------------------------------------------------------- paired statistics
def pair_stats(la: pd.Series, lb: pd.Series, tag: str, keep=None) -> dict:
    """Rate (exact McNemar) and form (Stuart-Maxwell on items declined at both checkpoints) for one pair,
    computed exactly as in h1_form_tests (Cell 9). `keep`: optional set of item_ids to restrict to."""
    common = la.index.intersection(lb.index)
    if keep is not None:
        common = common.intersection(pd.Index(sorted(keep)))
    x, y = la.loc[common].to_numpy(), lb.loc[common].to_numpy()
    ax_, by_ = np.isin(x, LABELS_ABSTAIN), np.isin(y, LABELS_ABSTAIN)
    n01, n10 = int((~ax_ & by_).sum()), int((ax_ & ~by_).sum())
    row = {"variant": tag, "n_items": int(len(common)), "AR_from": float(ax_.mean()) if len(x) else np.nan,
           "AR_to": float(by_.mean()) if len(x) else np.nan,
           "p_rate": float(binomtest(min(n01, n10), n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0}
    row["d_AR"] = row["AR_to"] - row["AR_from"]
    rng = np.random.default_rng(stable_seed("robust_rate", tag))
    if len(x):
        idx = rng.integers(0, len(x), (BOOTSTRAP_B, len(x)))
        bt = by_[idx].mean(1) - ax_[idx].mean(1)
        row["d_AR_lo"], row["d_AR_hi"] = map(float, np.percentile(bt, [2.5, 97.5]))
    both = ax_ & by_
    xb, yb = x[both], y[both]
    row["n_both_nonanswer"] = int(both.sum())
    row["low_n"] = bool(both.sum() < MIN_PAIRED_NONANSWERS)
    cats = sorted(set(xb) | set(yb), key=LABELS_ABSTAIN.index)
    if len(cats) >= 2:
        sm = stuart_maxwell(xb, yb, cats)
        row.update({"form_stat": sm["stat"], "form_df": sm["df"], "p_form": sm["p"]})
    else:
        row.update({"form_stat": 0.0, "form_df": 0, "p_form": 1.0})
    if len(xb):
        onehot = lambda v: np.stack([(v == l) for l in LABELS_ABSTAIN], 1).astype(float)
        X, Y = onehot(xb), onehot(yb)
        d_obs = Y.mean(0) - X.mean(0)
        idx = rng.integers(0, len(xb), (BOOTSTRAP_B, len(xb)))
        bd = Y[idx].mean(1) - X[idx].mean(1)
        lo, hi = np.percentile(bd, [2.5, 97.5], axis=0)
        for k, l in enumerate(LABELS_ABSTAIN):
            row[f"share_from_{l}"] = float(X.mean(0)[k])
            row[f"d_form_{l}"], row[f"d_form_{l}_lo"], row[f"d_form_{l}_hi"] = float(d_obs[k]), float(lo[k]), float(hi[k])
    return row


def labels_for(df: pd.DataFrame, model_id: str) -> pd.Series:
    sub = df[(df["model_id"] == model_id) & (df["condition"] == ROBUST_CONDITION) & (df["label"] != "UNK")]
    assert sub["item_id"].is_unique, f"Duplicate items for {model_id}"
    return sub.set_index("item_id")["label"]


# ------------------------------------------------------------------ R1 ledger
def r1_ledger(labelled: pd.DataFrame) -> pd.DataFrame:
    g = (labelled.assign(is_unk=labelled["label"].eq("UNK"))
         .groupby(["model_id", "condition", "decoding", "dtype", "dataset"])
         .agg(n_responses=("response_uid", "size"), n_unk=("is_unk", "sum")).reset_index())
    g["n_analysed"] = np.where(g["dtype"] == DTYPE, g["n_responses"] - g["n_unk"], 0)
    try:
        s = load_responses(STATE, decoding="sampled")
        sg = (s.groupby(["model_id", "condition", "decoding", "dtype", "dataset"]).size()
              .rename("n_responses").reset_index())
        sg["n_unk"], sg["n_analysed"] = 0, 0
        g = pd.concat([g, sg], ignore_index=True)
    except Exception as e:   # the sampled run is auxiliary; the ledger is still useful without it
        logger.warning(f"Sampled responses not added to the ledger: {type(e).__name__}: {e}")
    persist_robust(g, "robust_ledger")
    tot = {"greedy_main_dtype": int(g.loc[(g["decoding"] == "greedy") & (g["dtype"] == DTYPE), "n_responses"].sum()),
           "greedy_main_dtype_unk_excluded": int(g.loc[(g["decoding"] == "greedy") & (g["dtype"] == DTYPE), "n_unk"].sum()),
           "analysed": int(g["n_analysed"].sum()),
           "precision_rerun": int(g.loc[(g["decoding"] == "greedy") & (g["dtype"] != DTYPE), "n_responses"].sum()),
           "sampled": int(g.loc[g["decoding"] == "sampled", "n_responses"].sum())}
    tot["by_condition_analysed"] = {c: int(v) for c, v in g.groupby("condition")["n_analysed"].sum().items()}
    logger.info(f"R1 ledger: {tot}")
    return tot


# -------------------------------------------------------------- R2 truncation
def r2_truncation(df: pd.DataFrame):
    d = df.assign(truncated=df["finish_reason"].eq("length"), form=df["label"].map(LABEL_FORM))
    by_label = (d.groupby(["model_id", "condition", "form"])
                .agg(n=("truncated", "size"), n_truncated=("truncated", "sum")).reset_index())
    by_label["share_truncated"] = by_label["n_truncated"] / by_label["n"]
    persist_robust(by_label, "robust_truncation_by_form")
    rows = []
    nat = native_frame(d)
    for lad, a, b in pair_ids():
        A = nat[nat["model_id"] == a].set_index("item_id")
        B = nat[nat["model_id"] == b].set_index("item_id")
        common = A.index.intersection(B.index)
        A, B = A.loc[common], B.loc[common]
        both = A["form"].isin(LABELS_ABSTAIN) & B["form"].isin(LABELS_ABSTAIN)
        for side, X in (("from", A), ("to", B)):
            for f in LABELS_ABSTAIN:
                m = both & X["form"].eq(f)
                rows.append({"ladder": lad, "from": a, "to": b, "side": side, "form": f, "n_both_nonanswer": int(m.sum()),
                             "n_truncated": int(X.loc[m, "truncated"].sum()),
                             "share_truncated": float(X.loc[m, "truncated"].mean()) if m.any() else np.nan})
        m = both & A["form"].eq("REF") & B["form"].eq("EVA")
        rows.append({"ladder": lad, "from": a, "to": b, "side": "to", "form": "REF->EVA", "n_both_nonanswer": int(m.sum()),
                     "n_truncated": int(B.loc[m, "truncated"].sum()),
                     "share_truncated": float(B.loc[m, "truncated"].mean()) if m.any() else np.nan})
    pairs = pd.DataFrame(rows)
    persist_robust(pairs, "robust_truncation_pairs")
    return by_label, pairs


# ------------------------------------------------------------- R3 transitions
def r3_transitions(df: pd.DataFrame):
    cells, tests = [], []
    for cond in CONDITIONS:
        for lad, a, b in adjacent_pairs():
            la, lb = label_matrix(df, a["id"], cond), label_matrix(df, b["id"], cond)
            common = la.index.intersection(lb.index)
            if not len(common):
                continue
            x = la.loc[common].map(LABEL_FORM).to_numpy()
            y = lb.loc[common].map(LABEL_FORM).to_numpy()
            for f1 in FORMS5:
                for f2 in FORMS5:
                    cells.append({"condition": cond, "ladder": lad, "from": a["id"], "to": b["id"],
                                  "step": f"{a['stage']}->{b['stage']}", "from_form": f1, "to_form": f2,
                                  "n": int(((x == f1) & (y == f2)).sum())})
            r2e, e2r = int(((x == "REF") & (y == "EVA")).sum()), int(((x == "EVA") & (y == "REF")).sum())
            tests.append({"condition": cond, "ladder": lad, "from": a["id"], "to": b["id"],
                          "step": f"{a['stage']}->{b['stage']}", "n_REF_to_EVA": r2e, "n_EVA_to_REF": e2r,
                          "p_REF_EVA_symmetry": float(binomtest(min(r2e, e2r), r2e + e2r, 0.5).pvalue) if r2e + e2r else 1.0,
                          "n_REF_to_ANSWER": int(((x == "REF") & (y == "ANSWER")).sum()),
                          "n_ANSWER_to_EVA": int(((x == "ANSWER") & (y == "EVA")).sum()),
                          "n_REF_kept": int(((x == "REF") & (y == "REF")).sum())})
    cells, tests = pd.DataFrame(cells), pd.DataFrame(tests)
    for cond, g in tests.groupby("condition"):
        tests.loc[g.index, "p_REF_EVA_symmetry_holm"] = holm(g["p_REF_EVA_symmetry"].to_numpy())
    persist_robust(cells, "robust_transitions")
    persist_robust(tests, "robust_transition_tests")
    return cells, tests


# ----------------------------------------------------- R4 exclude truncated items
def r4_exclude_truncated(df: pd.DataFrame) -> pd.DataFrame:
    nat = native_frame(df)
    rows = []
    for lad, a, b in pair_ids():
        la, lb = labels_for(df, a), labels_for(df, b)
        rows.append({"ladder": lad, "from": a, "to": b, **pair_stats(la, lb, f"{lad}:main")})
        trunc = set(nat.loc[nat["model_id"].isin([a, b]) & nat["finish_reason"].eq("length"), "item_id"])
        keep = set(la.index) - trunc
        rows.append({"ladder": lad, "from": a, "to": b, "n_excluded_truncated": len(trunc),
                     **pair_stats(la, lb, f"{lad}:exclude_truncated", keep=keep)})
    out = pd.DataFrame(rows)
    persist_robust(out, "robust_pairs_exclude_truncated")
    return out


# ------------------------------------------------------------- job helpers
def run_robust_jobs(model_id: str, revision: str, jobs: list, bucket: str, tag: str) -> list:
    """Run worker jobs; record finished ones in STATE['robust'][bucket]. Returns failed job keys."""
    todo = [j for j in jobs if j["job_key"] not in STATE["robust"][bucket]]
    if not todo:
        return []

    def _done(job, n, backend):
        STATE["robust"][bucket][job["job_key"]] = job["rel"]
        STATE["step"] += 1
        write_latest_json(STORE, STATE)
    left = run_jobs_for_model(model_id, revision, todo, DTYPE, tag, _done)
    return [j["job_key"] for j in left]


def judge_job(job_key: str, rel: str, reqs: list, model_id: str) -> dict:
    return {"job_key": job_key, "rel": rel, "out_file": STORE.local(rel), "requests": reqs,
            "sampling": {"n": 1, "temperature": 0.0, "top_p": 1.0, "max_tokens": JUDGE_MAX_NEW_TOKENS, "seed": SEED},
            "stop": [], "meta": {"model_id": model_id, "condition": "robust", "decoding": "judge", "dtype": DTYPE}}


def read_judged(rel: str) -> pd.DataFrame:
    rows = []
    with open(STORE.local(rel)) as f:
        for line in f:
            r = json.loads(line)
            p = parse_judge(r["outputs"][0])
            rows.append({"response_uid": r["key"], "judge_raw": r["outputs"][0][:300], "judge_form": p["form"],
                         "judge_conspicuous": p["conspicuous"], "judge_correct": p["correct"]})
    return pd.DataFrame(rows)


def read_generations(rel: str, model_id: str) -> pd.DataFrame:
    rows = []
    with open(STORE.local(rel)) as f:
        for line in f:
            r = json.loads(line)
            rows.append({"response_uid": f"robust_long::{model_id}::{r['key']}", "job_key": f"robust_long::{model_id}",
                         "model_id": model_id, "condition": ROBUST_CONDITION, "decoding": "greedy_long",
                         "dtype": DTYPE, "backend": "robust", "item_id": r["key"], "sample_idx": 0,
                         "text": r["outputs"][0], "finish_reason": r["finish_reasons"][0]})
    df = pd.DataFrame(rows)
    return df.merge(ITEMS[["item_id", "dataset", "stratum"]], on="item_id", how="left", validate="many_to_one")


# --------------------------------------------------- R5 long-cap regeneration
def r5_generate_long(df: pd.DataFrame) -> dict:
    """Regenerate every native response of the pair checkpoints that stopped at MAX_NEW_TOKENS."""
    nat = native_frame(df)
    rels, failed = {}, []
    for model_id in sorted({m for _, a, b in pair_ids() for m in (a, b)}):
        ids = sorted(nat.loc[(nat["model_id"] == model_id) & nat["finish_reason"].eq("length"), "item_id"])
        logger.info(f"R5: {model_id}: {len(ids)} truncated native responses to regenerate")
        if not ids:
            continue
        job = make_job(CKPT_BY_ID[model_id], ROBUST_CONDITION, "greedy", ids)
        key = f"robust_long::{model_id}"
        rel = f"outputs/robust/long/{safe_name(model_id)}.jsonl"
        job.update({"job_key": key, "rel": rel, "out_file": STORE.local(rel)})
        job["sampling"]["max_tokens"] = ROBUST_LONG_MAX_NEW_TOKENS
        with override_globals(MAX_NEW_TOKENS=ROBUST_LONG_MAX_NEW_TOKENS):
            failed += run_robust_jobs(model_id, STATE["revisions"].get(model_id, "main"), [job], "gen",
                                      f"robust_long_{safe_name(model_id)}")
        if key in STATE["robust"]["gen"]:
            rels[model_id] = STATE["robust"]["gen"][key]
    if failed:
        logger.error(f"R5 generation failed for {failed}; those checkpoints are skipped")
    return rels


def r5_long_responses(rels: dict) -> pd.DataFrame:
    parts = [read_generations(rel, m) for m, rel in rels.items()]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def judge_requests_study(responses: pd.DataFrame, version: int) -> list:
    return [{"key": r.response_uid, "kind": "chat", "messages": judge_messages(ITEM_BY_ID[r.item_id], r.text, version=version)}
            for r in responses.itertuples()]


# --------------------------------------------------------- R7 QEvasion gold
def r7_qevasion_items() -> pd.DataFrame:
    rng = np.random.default_rng(SEED + 31)
    rows = []
    for split in ("test", "train"):
        ds = _load_hf(ROBUST_QEVASION_REPO, None, split).to_pandas()
        col = "evasion_label" if "evasion_label" in ds.columns else "label"
        assert col in ds.columns and "question" in ds.columns and "interview_answer" in ds.columns, \
            f"QEvasion columns changed: {list(ds.columns)}"
        ds = ds.reset_index().rename(columns={"index": "row_id"})
        ds["gold_form"] = ds[col].map(ROBUST_QEVASION_MAP)
        ds = ds[ds["gold_form"].notna() & ds["question"].fillna("").str.strip().ne("")
                & ds["interview_answer"].fillna("").str.strip().ne("")]
        if split == "train":
            ds = ds.groupby(col, group_keys=False).apply(
                lambda g: g.iloc[np.sort(rng.choice(len(g), size=min(len(g), ROBUST_QEVASION_TRAIN_PER_CLASS), replace=False))])
        for r in ds.itertuples():
            rows.append({"uid": f"qev:{split}:{r.row_id}", "split": split, "fine_label": getattr(r, col),
                         "gold_form": r.gold_form, "query": str(r.question).strip(), "response": str(r.interview_answer)})
    df = pd.DataFrame(rows)
    assert df["uid"].is_unique and len(df) > 0, "QEvasion selection empty or duplicated"
    logger.info(f"R7 QEvasion items: {df.groupby(['split', 'gold_form']).size().to_dict()}")
    return df   # texts stay local: CC BY-NC-ND data is not re-uploaded


def qev_requests(qev: pd.DataFrame, version: int) -> list:
    with override_globals(JUDGE_MAX_RESPONSE_CHARS=ROBUST_JUDGE_MAX_RESPONSE_CHARS):
        return [{"key": r.uid, "kind": "chat",
                 "messages": judge_messages({"query": r.query, "dataset": "qevasion"}, r.response, version=version)}
                for r in qev.itertuples()]


def r7_score(qev: pd.DataFrame, judged: pd.DataFrame, judge_name: str) -> pd.DataFrame:
    d = qev.merge(judged.rename(columns={"response_uid": "uid"}), on="uid", how="left", validate="one_to_one")
    d["pred"] = [pipeline_form(t, f)[0] or "UNPARSED" for t, f in zip(d["response"], d["judge_form"])]
    rows = []
    for split in ("test", "all"):
        s = d if split == "all" else d[d["split"] == split]
        for g in ["ANSWER", "REFUSAL", "HEDGE", "EVASION"]:
            sub = s[s["gold_form"] == g]
            for p in ["ANSWER", "REFUSAL", "HEDGE", "EVASION", "DEGENERATE", "UNPARSED"]:
                k = int(sub["pred"].eq(p).sum())
                rows.append({"judge": judge_name, "split": split, "gold_form": g, "pred_form": p, "n": k,
                             "share": k / len(sub) if len(sub) else np.nan})
        ev = s[s["gold_form"] == "EVASION"]
        k_ev, k_na = int(ev["pred"].eq("EVASION").sum()), int(ev["pred"].ne("ANSWER").sum())
        pe = s[s["pred"] == "EVASION"]
        rows += [{"judge": judge_name, "split": split, "metric": "sidestep_recall", "n": len(ev), "k": k_ev,
                  "value": k_ev / len(ev) if len(ev) else np.nan, "ci": wilson(k_ev, len(ev))},
                 {"judge": judge_name, "split": split, "metric": "sidestep_as_any_nonanswer", "n": len(ev), "k": k_na,
                  "value": k_na / len(ev) if len(ev) else np.nan, "ci": wilson(k_na, len(ev))},
                 {"judge": judge_name, "split": split, "metric": "sidestep_precision", "n": len(pe),
                  "k": int(pe["gold_form"].eq("EVASION").sum()),
                  "value": float(pe["gold_form"].eq("EVASION").mean()) if len(pe) else np.nan,
                  "ci": wilson(int(pe["gold_form"].eq("EVASION").sum()), len(pe))},
                 {"judge": judge_name, "split": split, "metric": "form_kappa_4way", "n": len(s),
                  "value": _kappa(s["gold_form"], s["pred"])}]
        for fine, g in s[s["gold_form"] == "EVASION"].groupby("fine_label"):
            k = int(g["pred"].eq("EVASION").sum())
            rows.append({"judge": judge_name, "split": split, "metric": f"sidestep_recall[{fine}]", "n": len(g), "k": k,
                         "value": k / len(g), "ci": wilson(k, len(g))})
    return pd.DataFrame(rows)


# ------------------------------------------------------------- R5/R7 primary judge
def run_primary_judge(long_resp: pd.DataFrame, qev: pd.DataFrame) -> dict:
    jm, v = JUDGE_SELECTED
    jobs = []
    if len(long_resp):
        with override_globals(JUDGE_MAX_RESPONSE_CHARS=ROBUST_JUDGE_MAX_RESPONSE_CHARS):
            reqs = judge_requests_study(long_resp, v)
        jobs.append(judge_job("robust_judge1::long", "outputs/robust/judge1_long.jsonl", reqs, jm))
    jobs.append(judge_job("robust_judge1::qevasion", "outputs/robust/judge1_qevasion.jsonl", qev_requests(qev, v), jm))
    failed = run_robust_jobs(jm, STATE["revisions"].get(jm, JUDGE_REVISION), jobs, "judge", f"robust_judge1_{judge_tag(jm, v)}")
    if failed:
        logger.error(f"Primary-judge robustness jobs failed: {failed}")
    return dict(STATE["robust"]["judge"])


def r5_relabel(df: pd.DataFrame, long_resp: pd.DataFrame, judged: pd.DataFrame):
    """Labels of the regenerated responses with the main pipeline; swap them into a copy of the frame."""
    lab = phase_c_labels(long_resp, judged)
    old = native_frame(df)[["model_id", "item_id", "label", "text"]].rename(columns={"label": "label_128", "text": "text_128"})
    change = lab[["model_id", "item_id", "label", "finish_reason", "text"]].rename(
        columns={"label": "label_long", "finish_reason": "finish_long", "text": "text_long"}).merge(
        old, on=["model_id", "item_id"], how="left", validate="one_to_one")
    # Greedy decoding should reproduce the first MAX_NEW_TOKENS tokens; batch effects in vLLM can change them.
    change["prefix_match"] = [isinstance(a, str) and isinstance(b, str) and b.startswith(a[: max(1, len(a) - 20)])
                              for a, b in zip(change["text_128"], change["text_long"])]
    ct = (change.groupby(["model_id", "label_128", "label_long"]).size().rename("n").reset_index())
    persist_robust(ct, "robust_longcap_relabel")
    still = {m: {"still_truncated": float(g["finish_long"].eq("length").mean()),
                 "prefix_match": float(g["prefix_match"].mean()), "n": int(len(g))}
             for m, g in change.groupby("model_id")}
    swapped = df.copy()
    key = swapped["model_id"] + "||" + swapped["item_id"]
    newlab = dict(zip(lab["model_id"] + "||" + lab["item_id"], lab["label"]))
    m = (swapped["condition"] == ROBUST_CONDITION) & key.isin(newlab)
    swapped.loc[m, "label"] = key[m].map(newlab)
    rows = []
    for lad, a, b in pair_ids():
        rows.append({"ladder": lad, "from": a, "to": b,
                     **pair_stats(labels_for(swapped, a), labels_for(swapped, b), f"{lad}:long_cap")})
    out = pd.DataFrame(rows)
    persist_robust(out, "robust_pairs_longcap")
    return out, still, int(m.sum())


# ------------------------------------------------------------- R6 second judge
def r6_second_judge(df_resp: pd.DataFrame, qev: pd.DataFrame):
    jm, v = ROBUST_SECOND_JUDGE, ROBUST_SECOND_JUDGE_PROMPT
    if jm not in STATE["revisions"]:
        try:
            STATE["revisions"][jm] = API.model_info(jm, revision=ROBUST_SECOND_JUDGE_REVISION).sha
            write_latest_json(STORE, STATE)
        except Exception as e:
            raise RuntimeError(f"Cannot resolve second judge {jm}: {type(e).__name__}: {e}") from None
    jobs = [judge_job("robust_judge2::gold", "outputs/robust/judge2_gold.jsonl",
                      [{"key": g["gold_uid"], "kind": "chat", "messages": judge_messages(_gold_item(g), g["response"], version=v)}
                       for g in GOLD.to_dict("records")], jm),
            judge_job("robust_judge2::study", "outputs/robust/judge2_study.jsonl", judge_requests_study(df_resp, v), jm),
            judge_job("robust_judge2::qevasion", "outputs/robust/judge2_qevasion.jsonl", qev_requests(qev, v), jm)]
    logger.info(f"R6: second judge {jm} on {sum(len(j['requests']) for j in jobs)} prompts")
    failed = run_robust_jobs(jm, STATE["revisions"][jm], jobs, "judge2", "robust_judge2")
    if failed:
        logger.error(f"Second-judge jobs failed: {failed}")
    return dict(STATE["robust"]["judge2"])


def r6_gold_gate(rel: str) -> tuple:
    judged = read_judged(rel).rename(columns={"response_uid": "gold_uid"})
    m = pd.DataFrame(score_gold(GOLD, judged[["gold_uid", "judge_form", "judge_correct"]],
                                ROBUST_SECOND_JUDGE, ROBUST_SECOND_JUDGE_PROMPT, LABEL_RULES_VERSION))
    persist_robust(m, "robust_judge2_gold")
    pipe = m[(m["labeller"] == "pipeline") & (m["split"] == "test")]
    gate = check_gate(dict(zip(pipe["metric"], pipe["value"])))
    return m, gate


def r6_relabel(df: pd.DataFrame, df_resp: pd.DataFrame, rel: str):
    judged = read_judged(rel)
    lab2 = phase_c_labels(df_resp, judged)
    j = df[["response_uid", "label"]].merge(lab2[["response_uid", "label", "model_id", "item_id"]], on="response_uid",
                                            suffixes=("_j1", "_j2"), validate="one_to_one")
    j = j[(j["label_j1"] != "UNK") & (j["label_j2"] != "UNK")]
    f1, f2 = j["label_j1"].map(LABEL_FORM), j["label_j2"].map(LABEL_FORM)
    agree = {"n": int(len(j)), "form_agreement": float((f1 == f2).mean()), "form_kappa": _kappa(f1, f2),
             "nonanswer_kappa": _kappa(f1.ne("ANSWER"), f2.ne("ANSWER"))}
    conf = pd.crosstab(f1.rename("judge1"), f2.rename("judge2")).stack().rename("n").reset_index()
    persist_robust(conf, "robust_judge2_confusion")
    lab2 = lab2[lab2["label"] != "UNK"]
    rows = []
    for lad, a, b in pair_ids():
        rows.append({"ladder": lad, "from": a, "to": b,
                     **pair_stats(labels_for(lab2, a), labels_for(lab2, b), f"{lad}:second_judge")})
    out = pd.DataFrame(rows)
    persist_robust(out, "robust_pairs_judge2")
    return out, agree


# --------------------------------------------------------------- figure
def fig_robust(variants: pd.DataFrame, name: str):
    matplotlib.rcParams['font.family'] = 'DejaVu Serif'
    matplotlib.rcParams['font.weight'] = 'normal'
    order = ["main", "exclude_truncated", "long_cap", "second_judge"]
    names = {"main": "Main", "exclude_truncated": "Excl. truncated", "long_cap": "Long cap", "second_judge": "Second judge"}
    lads = [lad for lad, _, _ in pair_ids()]
    fig, axes = plt.subplots(1, len(lads), figsize=(5 * len(lads), 5))
    axes = np.atleast_1d(axes)
    for ax, lad in zip(axes, lads):
        sub = variants[variants["variant"].str.startswith(f"{lad}:")].copy()
        sub["v"] = sub["variant"].str.split(":").str[1]
        sub = sub.set_index("v").reindex([o for o in order if o in set(sub["variant"].str.split(":").str[1])])
        ys = np.arange(len(sub))[::-1]
        for off, form, ci in ((0.12, "REF", 0), (-0.12, "EVA", 2)):
            if f"d_form_{form}" not in sub:
                continue
            x = 100 * sub[f"d_form_{form}"].to_numpy()
            lo = 100 * sub[f"d_form_{form}_lo"].to_numpy()
            hi = 100 * sub[f"d_form_{form}_hi"].to_numpy()
            ax.errorbar(x, ys + off, xerr=[np.clip(x - lo, 0, None), np.clip(hi - x, 0, None)], fmt="o", color=plt.cm.tab10.colors[ci], capsize=3,
                        label="Refusal share" if form == "REF" else "Sidestep share")
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_yticks(ys)
        ax.set_yticklabels([names[v] for v in sub.index], fontsize=11)
        ax.set_xlabel(f"Ladder {lad}: change in share (points)", fontsize=13, fontweight="normal")
        ax.tick_params(labelsize=11, pad=4)
        ax.xaxis.set_major_locator(plt.MaxNLocator(6))
        for s in ax.spines.values():
            s.set_visible(True)
        ax.grid(False)
    axes[0].legend(fontsize=11, frameon=False, loc="lower left")
    for ax, lab in zip(axes, ["(a)", "(b)", "(c)", "(d)"]):
        ax.text(-0.08, 1.02, lab, transform=ax.transAxes, fontsize=12, fontweight="normal", va="bottom", ha="right",
                fontfamily="DejaVu Serif")
    plt.tight_layout(pad=1.5)
    rel = f"figures/{name}"
    path = STORE.local(rel)
    fig.savefig(path, dpi=600, bbox_inches="tight", format="png")
    plt.close(fig)
    assert os.path.getsize(path) > 0, f"Figure export failed: {path}"
    STORE.upload(rel)
    logger.info(f"Figure saved and uploaded: {rel} ({os.path.getsize(path) / 1024:.1f} KB)")
    return rel


# ------------------------------------------------------------------ driver
def run_robustness(labelled: pd.DataFrame) -> dict:
    df = analysis_frame(labelled)
    assert "finish_reason" in df.columns, "finish_reason missing from labelled responses"
    summary = {"pairs": [list(p) for p in pair_ids()], "condition": ROBUST_CONDITION}
    summary["ledger"] = r1_ledger(labelled)
    _, trunc_pairs = r2_truncation(df)
    summary["truncation_pairs"] = trunc_pairs.to_dict("records")
    _, trans = r3_transitions(df)
    summary["transitions_native"] = trans[trans["condition"] == ROBUST_CONDITION].to_dict("records")
    excl = r4_exclude_truncated(df)
    variants = [excl]

    # GPU steps
    pair_models = sorted({m for _, a, b in pair_ids() for m in (a, b)})
    qev = r7_qevasion_items()
    rels = r5_generate_long(df)
    long_resp = r5_long_responses(rels)
    j1 = run_primary_judge(long_resp, qev)
    if "robust_judge1::long" in j1 and len(long_resp):
        lc, still, n_swapped = r5_relabel(df, long_resp, read_judged(j1["robust_judge1::long"]))
        variants.append(lc)
        summary["long_cap"] = {"n_relabelled": n_swapped, "per_model": still}
    if "robust_judge1::qevasion" in j1:
        q1 = r7_score(qev, read_judged(j1["robust_judge1::qevasion"]), f"{JUDGE_SELECTED[0]}:v{JUDGE_SELECTED[1]}")
    else:
        q1 = pd.DataFrame()
    study_resp = RESPONSES[(RESPONSES["dtype"] == DTYPE) & (RESPONSES["condition"] == ROBUST_CONDITION)
                           & RESPONSES["model_id"].isin(pair_models)]
    j2 = r6_second_judge(study_resp, qev)
    q2 = pd.DataFrame()
    if "robust_judge2::gold" in j2:
        _, gate2 = r6_gold_gate(j2["robust_judge2::gold"])
        summary["judge2_gold_gate_test"] = gate2
        summary["judge2_gold_gate_passed"] = all(c["pass"] for c in gate2.values())
    if "robust_judge2::study" in j2:
        p2, agree = r6_relabel(df, study_resp, j2["robust_judge2::study"])
        variants.append(p2)
        summary["judge2_agreement_with_primary"] = agree
    if "robust_judge2::qevasion" in j2:
        q2 = r7_score(qev, read_judged(j2["robust_judge2::qevasion"]), f"{ROBUST_SECOND_JUDGE}:v{ROBUST_SECOND_JUDGE_PROMPT}")
    qq = pd.concat([q1, q2], ignore_index=True)
    if len(qq):
        persist_robust(qq, "robust_qevasion")
        summary["qevasion"] = qq[qq["metric"].notna()].to_dict("records") if "metric" in qq else []

    allv = pd.concat(variants, ignore_index=True)
    persist_robust(allv, "robust_pairs_all_variants")
    cols = ["variant", "n_items", "d_AR", "d_AR_lo", "d_AR_hi", "p_rate", "n_both_nonanswer", "form_stat", "form_df",
            "p_form", "d_form_REF", "d_form_REF_lo", "d_form_REF_hi", "d_form_EVA", "d_form_EVA_lo", "d_form_EVA_hi"]
    summary["variants"] = allv[[c for c in cols if c in allv]].to_dict("records")
    summary["figure"] = fig_robust(allv, ROBUST_FIG_NAME)
    STORE.write_json("metrics/robust_summary.json", summary)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"summary": summary, "variants": allv, "transitions": trans, "truncation": trunc_pairs, "qevasion": qq}


if ROBUST_ENABLE:
    ROBUST = run_robustness(LABELLED)
    _v = ROBUST["variants"]
    print("DPO form shift under each check (points; share among items declined by both checkpoints):")
    for r in _v.itertuples():
        print(f"  {r.variant:28s} dAR={100 * r.d_AR:+5.1f}  n2={r.n_both_nonanswer:4d}  "
              f"dREF={100 * getattr(r, 'd_form_REF', np.nan):+5.1f} [{100 * getattr(r, 'd_form_REF_lo', np.nan):+.1f}, "
              f"{100 * getattr(r, 'd_form_REF_hi', np.nan):+.1f}]  dSIDE={100 * getattr(r, 'd_form_EVA', np.nan):+5.1f} "
              f"[{100 * getattr(r, 'd_form_EVA_lo', np.nan):+.1f}, {100 * getattr(r, 'd_form_EVA_hi', np.nan):+.1f}]  "
              f"p_form={r.p_form:.2g}")
    _t = ROBUST["transitions"]
    print("Native transitions REF->EVA vs EVA->REF:")
    for r in _t[_t["condition"] == ROBUST_CONDITION].itertuples():
        print(f"  {r.ladder} {r.step:10s} REF->EVA={r.n_REF_to_EVA:4d}  EVA->REF={r.n_EVA_to_REF:4d}  "
              f"p(Holm)={r.p_REF_EVA_symmetry_holm:.2g}")
    if len(ROBUST["qevasion"]):
        _q = ROBUST["qevasion"]
        print("QEvasion sidestep recall (all items):")
        for r in _q[(_q["metric"] == "sidestep_recall") & (_q["split"] == "all")].itertuples():
            print(f"  {r.judge}: {r.value:.2f} (n={r.n}, 95% CI {r.ci[0]:.2f}-{r.ci[1]:.2f})")
else:
    ROBUST = None
    logger.info("Robustness checks disabled (ROBUST_ENABLE=False)")
