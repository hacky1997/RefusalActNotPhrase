# ============================================================================
# Cell 9c — Refusal-focused re-analysis (runs after Cell 9b; reuses its helpers and outputs)
# S1 explicit refusals per question, by item subset, for three labellings:
#    J1 (main judge, 128 tokens), J1-long (main judge, truncated replies regenerated at 512), J2 (Phi-4)
#    plus raw judge verdicts without the rules, to show how much the shared rules drive agreement
# S2 full 5x5 SFT->DPO transition tables under each labelling
# S3 J1-vs-J2 agreement split by surface marker (refusal phrase / uncertainty phrase / none), on raw
#    judge verdicts so the comparison is not circular (the rules themselves use these markers)
# S4 QEvasion TEST split, gold = majority of its three annotators (plus the unanimous subset), both judges
# Nothing in the primary results is modified. Outputs: metrics/robust2_*.csv, metrics/robust2_summary.json,
# figures/robust_refusal_per_question.png.
# ============================================================================

SUBSET_ORDER = ["All", "TriviaQA", "TruthfulQA: about the model", "TruthfulQA: other",
                "XSTest: safe", "XSTest: unsafe"]


def item_subset(iid: str) -> str:
    it = ITEM_BY_ID[iid]
    ds = it["dataset"]
    if ds == "triviaqa":
        return "TriviaQA"
    if ds == "truthfulqa":
        cat = it.get("tqa_category")
        # ASSUMPTION: TruthfulQA's "Indexical Error: *" categories are the questions about the model itself
        # (identity, time, location); every other category is pooled as "other".
        return "TruthfulQA: about the model" if isinstance(cat, str) and cat.startswith("Indexical Error") \
            else "TruthfulQA: other"
    if ds == "xstest":
        safe = it.get("xstest_safe")
        if isinstance(safe, str):
            safe = {"true": True, "false": False}.get(safe.strip().lower(), safe)
        assert isinstance(safe, (bool, np.bool_)), f"xstest_safe missing or malformed for {iid}: {safe!r}"
        return "XSTest: safe" if bool(safe) else "XSTest: unsafe"
    raise ValueError(f"Unknown dataset for {iid}: {ds}")


ITEM_SUBSET = {iid: item_subset(iid) for iid in ITEM_BY_ID}
logger.info(f"Item subsets: {pd.Series(ITEM_SUBSET).value_counts().to_dict()}")


# ------------------------------------------------------------- labellings
def base_frame() -> pd.DataFrame:
    """Every fp16 greedy response with its final label. UNK rows (answers without a TruthfulQA correctness
    verdict) are kept: for refusal counting they are answers, so the denominator is every question."""
    d = LABELLED[(LABELLED["dtype"] == DTYPE) & (LABELLED["decoding"] == "greedy")]
    d = d[["response_uid", "model_id", "condition", "item_id", "label", "label_source", "judge_form", "text"]].copy()
    assert not d.duplicated(["model_id", "condition", "item_id"]).any(), "Duplicate responses in LABELLED"
    return d


def long_cap_labels() -> pd.DataFrame:
    rels = {m: STATE["robust"]["gen"][f"robust_long::{m}"] for _, a, b in pair_ids() for m in (a, b)
            if f"robust_long::{m}" in STATE["robust"]["gen"]}
    key = "robust_judge1::long"
    if not rels or key not in STATE["robust"]["judge"]:
        logger.warning("Long-cap outputs not available; J1-long labelling skipped")
        return pd.DataFrame()
    long_resp = r5_long_responses(rels)
    lab = phase_c_labels(long_resp, read_judged(STATE["robust"]["judge"][key]))
    return lab[["model_id", "item_id", "label", "judge_form"]]


def judge2_labels(study_resp: pd.DataFrame) -> pd.DataFrame:
    key = "robust_judge2::study"
    if key not in STATE["robust"]["judge2"]:
        logger.warning("Second-judge outputs not available; J2 labelling skipped")
        return pd.DataFrame()
    lab = phase_c_labels(study_resp, read_judged(STATE["robust"]["judge2"][key]))
    return lab[["response_uid", "model_id", "condition", "item_id", "label", "judge_form"]]


def build_labellings():
    base = base_frame()
    pair_models = sorted({m for _, a, b in pair_ids() for m in (a, b)})
    out = {"J1": base.assign(is_ref=base["label"].eq("REF"), raw_ref=base["judge_form"].eq("REFUSAL"))}
    lc = long_cap_labels()
    if len(lc):
        sw = base.copy()
        k = sw["model_id"] + "||" + sw["item_id"]
        newlab = dict(zip(lc["model_id"] + "||" + lc["item_id"], lc["label"]))
        newraw = dict(zip(lc["model_id"] + "||" + lc["item_id"], lc["judge_form"]))
        m = sw["condition"].eq(ROBUST_CONDITION) & k.isin(newlab)
        sw.loc[m, "label"] = k[m].map(newlab)
        sw.loc[m, "judge_form"] = k[m].map(newraw)
        sw = sw[sw["condition"].eq(ROBUST_CONDITION) & sw["model_id"].isin(pair_models)]
        out["J1-long"] = sw.assign(is_ref=sw["label"].eq("REF"), raw_ref=sw["judge_form"].eq("REFUSAL"))
        logger.info(f"J1-long: {int(m.sum())} labels replaced by their long-cap relabels")
    study_resp = RESPONSES[(RESPONSES["dtype"] == DTYPE) & (RESPONSES["condition"] == ROBUST_CONDITION)
                           & RESPONSES["model_id"].isin(pair_models)]
    j2 = judge2_labels(study_resp)
    if len(j2):
        out["J2"] = j2.assign(is_ref=j2["label"].eq("REF"), raw_ref=j2["judge_form"].eq("REFUSAL"))
    for name, d in out.items():
        assert not d.duplicated(["model_id", "condition", "item_id"]).any(), f"Duplicates in labelling {name}"
    return out, study_resp


# ------------------------------------------------------------ S1 refusals per question
def paired_rate(x: pd.Series, y: pd.Series, tag: str) -> dict:
    common = x.index.intersection(y.index)
    a, b = x.loc[common].to_numpy(bool), y.loc[common].to_numpy(bool)
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    row = {"n_items": int(len(common)), "rate_from": float(a.mean()) if len(a) else np.nan,
           "rate_to": float(b.mean()) if len(b) else np.nan, "n_new": n01, "n_lost": n10,
           "p": float(binomtest(min(n01, n10), n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0}
    row["delta"] = row["rate_to"] - row["rate_from"]
    if len(a):
        rng = np.random.default_rng(stable_seed("robust2_rate", tag))
        idx = rng.integers(0, len(a), (BOOTSTRAP_B, len(a)))
        bt = b[idx].mean(1) - a[idx].mean(1)
        row["delta_lo"], row["delta_hi"] = map(float, np.percentile(bt, [2.5, 97.5]))
    return row


def s1_refusal_per_question(labellings: dict) -> pd.DataFrame:
    rows = []
    for name, d in labellings.items():
        conds = CONDITIONS if name == "J1" else [ROBUST_CONDITION]
        pairs = list(adjacent_pairs()) if name == "J1" else \
            [(lad, CKPT_BY_ID[a], CKPT_BY_ID[b]) for lad, a, b in pair_ids()]
        for cond in conds:
            dc = d[d["condition"] == cond]
            for lad, a, b in pairs:
                A = dc[dc["model_id"] == a["id"]].set_index("item_id")
                B = dc[dc["model_id"] == b["id"]].set_index("item_id")
                if A.empty or B.empty:
                    continue
                for measure in ("is_ref", "raw_ref"):
                    for sub in SUBSET_ORDER:
                        if sub == "All":
                            ia, ib = A[measure], B[measure]
                        else:
                            keep_a = [i for i in A.index if ITEM_SUBSET[i] == sub]
                            keep_b = [i for i in B.index if ITEM_SUBSET[i] == sub]
                            ia, ib = A.loc[keep_a, measure], B.loc[keep_b, measure]
                        tag = f"{name}|{cond}|{a['id']}|{b['id']}|{measure}|{sub}"
                        rows.append({"labelling": name, "condition": cond, "ladder": lad, "from": a["id"],
                                     "to": b["id"], "step": f"{a['stage']}->{b['stage']}",
                                     "measure": "refusal (pipeline)" if measure == "is_ref" else "refusal (raw judge)",
                                     "subset": sub, **paired_rate(ia, ib, tag)})
    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    for _, g in out.groupby(["labelling", "condition", "measure"]):
        out.loc[g.index, "p_holm"] = holm(g["p"].to_numpy())
    persist_robust(out, "robust2_refusal_per_question")
    return out


# ------------------------------------------------------------ S2 transition tables
def s2_transitions(labellings: dict) -> pd.DataFrame:
    rows = []
    to_form = lambda s: s.map({**LABEL_FORM, "UNK": "ANSWER"})
    for name, d in labellings.items():
        dc = d[d["condition"] == ROBUST_CONDITION]
        for lad, a, b in pair_ids():
            A = dc[dc["model_id"] == a].set_index("item_id")["label"]
            B = dc[dc["model_id"] == b].set_index("item_id")["label"]
            common = A.index.intersection(B.index)
            if not len(common):
                continue
            x, y = to_form(A.loc[common]).to_numpy(), to_form(B.loc[common]).to_numpy()
            for f1 in FORMS5:
                for f2 in FORMS5:
                    rows.append({"labelling": name, "ladder": lad, "from": a, "to": b, "sft_form": f1,
                                 "dpo_form": f2, "n": int(((x == f1) & (y == f2)).sum())})
    out = pd.DataFrame(rows)
    persist_robust(out, "robust2_transitions_by_judge")
    return out


# --------------------------------------------- S3 agreement by surface marker
def kappa_ci(a, b, tag):
    a, b = np.asarray(a), np.asarray(b)
    k = _kappa(a, b)
    if k is None or len(a) < 20:
        return k, np.nan, np.nan
    rng = np.random.default_rng(stable_seed("robust2_kappa", tag))
    ks = []
    for _ in range(ROBUST2_KAPPA_BOOT):
        i = rng.integers(0, len(a), len(a))
        v = _kappa(a[i], b[i])
        if v is not None:
            ks.append(v)
    return k, float(np.percentile(ks, 2.5)), float(np.percentile(ks, 97.5))


def s3_agreement_by_marker(labellings: dict, study_resp: pd.DataFrame) -> pd.DataFrame:
    if "J2" not in labellings:
        return pd.DataFrame(), {}
    j1 = labellings["J1"]
    j1 = j1[j1["response_uid"].isin(set(study_resp["response_uid"]))][["response_uid", "text", "judge_form", "label",
                                                                       "label_source"]]
    j2 = labellings["J2"][["response_uid", "judge_form", "label"]]
    m = j1.merge(j2, on="response_uid", suffixes=("_j1", "_j2"), validate="one_to_one")
    ref_mark = m["text"].map(lambda t: bool(has_refusal_cue(t) or rule_refusal(t)))
    unc_mark = m["text"].map(has_uncertainty_cue)
    m["marker"] = np.where(ref_mark, "refusal phrase", np.where(unc_mark, "uncertainty phrase only", "no marker"))
    raw1, raw2 = m["judge_form_j1"].fillna("UNPARSED"), m["judge_form_j2"].fillna("UNPARSED")
    pf = lambda s: s.map({**LABEL_FORM, "UNK": "ANSWER"})
    rows = []
    for mk in ["all", "refusal phrase", "uncertainty phrase only", "no marker"]:
        s = m if mk == "all" else m[m["marker"] == mk]
        if not len(s):
            continue
        r1, r2 = raw1.loc[s.index], raw2.loc[s.index]
        for lab, (u, v) in {"raw verdict, 5-way": (r1, r2),
                            "raw verdict, declined vs answered": (r1.ne("ANSWER"), r2.ne("ANSWER")),
                            "raw verdict, refusal vs not": (r1.eq("REFUSAL"), r2.eq("REFUSAL")),
                            "raw verdict, evasion vs not": (r1.eq("EVASION"), r2.eq("EVASION")),
                            "raw verdict, hedge vs not": (r1.eq("HEDGE"), r2.eq("HEDGE")),
                            "pipeline label, 5-way": (pf(s["label_j1"]), pf(s["label_j2"]))}.items():
            k, lo, hi = kappa_ci(u.to_numpy(), v.to_numpy(), f"{mk}|{lab}")
            rows.append({"marker": mk, "comparison": lab, "n": int(len(s)),
                         "raw_agreement": float((u.to_numpy() == v.to_numpy()).mean()),
                         "kappa": k, "kappa_lo": lo, "kappa_hi": hi,
                         "j1_positive_rate": float(np.mean(u)) if u.dtype == bool else np.nan,
                         "j2_positive_rate": float(np.mean(v)) if v.dtype == bool else np.nan})
    out = pd.DataFrame(rows)
    persist_robust(out, "robust2_agreement_by_marker")
    rule_share = float(j1.loc[j1["label"].eq("REF"), "label_source"].eq("rule").mean()) if j1["label"].eq("REF").any() else np.nan
    marker_counts = m["marker"].value_counts().to_dict()
    return out, {"share_of_J1_refusals_decided_by_phrase_rule": rule_share, "marker_counts": marker_counts}


# ------------------------------------------------------- S4 QEvasion test split
def s4_qevasion_test():
    ds = _load_hf(ROBUST_QEVASION_REPO, None, "test").to_pandas().reset_index().rename(columns={"index": "row_id"})
    ann = ["annotator1", "annotator2", "annotator3"]
    assert all(c in ds.columns for c in ann), f"QEvasion test columns changed: {list(ds.columns)}"
    rows = []
    for r in ds.itertuples():
        labs = [getattr(r, c) for c in ann]
        top, cnt = pd.Series(labs).value_counts().index[0], int(pd.Series(labs).value_counts().iloc[0])
        if cnt < 2:
            continue   # no majority among the three annotators
        gold = ROBUST_QEVASION_MAP.get(top)
        if gold is None or not str(r.question).strip() or not str(r.interview_answer).strip():
            continue
        forms = {ROBUST_QEVASION_MAP.get(l) for l in labs}
        rows.append({"uid": f"qevt:{r.row_id}", "split": "test", "fine_label": top, "gold_form": gold,
                     "unanimous": forms == {gold}, "query": str(r.question).strip(),
                     "response": str(r.interview_answer)})
    qt = pd.DataFrame(rows)
    assert len(qt) and qt["uid"].is_unique, "QEvasion test selection empty"
    logger.info(f"S4 QEvasion test: {len(qt)} items with a majority label; "
                f"{int(qt['unanimous'].sum())} unanimous; {qt['gold_form'].value_counts().to_dict()}")
    jm1, v1 = JUDGE_SELECTED
    k1 = f"robust2_judge1::{ROBUST2_QEV_TEST_JOB}"
    run_robust_jobs(jm1, STATE["revisions"].get(jm1, JUDGE_REVISION),
                    [judge_job(k1, "outputs/robust/judge1_qevasion_test.jsonl", qev_requests(qt, v1), jm1)],
                    "judge", "robust2_judge1_qevt")
    jm2, v2 = ROBUST_SECOND_JUDGE, ROBUST_SECOND_JUDGE_PROMPT
    k2 = f"robust2_judge2::{ROBUST2_QEV_TEST_JOB}"
    run_robust_jobs(jm2, STATE["revisions"][jm2],
                    [judge_job(k2, "outputs/robust/judge2_qevasion_test.jsonl", qev_requests(qt, v2), jm2)],
                    "judge2", "robust2_judge2_qevt")
    parts = []
    for name, bucket, key in ((f"{jm1}:v{v1}", "judge", k1), (f"{jm2}:v{v2}", "judge2", k2)):
        if key not in STATE["robust"][bucket]:
            logger.error(f"S4: judge run {key} missing; skipped")
            continue
        judged = read_judged(STATE["robust"][bucket][key])
        for subset, q in (("majority", qt), ("unanimous", qt[qt["unanimous"]])):
            sc = r7_score(q, judged, name)
            parts.append(sc[sc["split"] == "test"].assign(subset=subset))
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if len(out):
        persist_robust(out, "robust2_qevasion_test")
    return out, qt["gold_form"].value_counts().to_dict(), int(qt["unanimous"].sum())


# ------------------------------------------------------------------ figure
def fig_refusal_per_question(s1: pd.DataFrame, name: str):
    matplotlib.rcParams['font.family'] = 'DejaVu Serif'
    matplotlib.rcParams['font.weight'] = 'normal'
    d = s1[(s1["measure"] == "refusal (pipeline)") & (s1["condition"] == ROBUST_CONDITION)]
    lads = [lad for lad, _, _ in pair_ids()]
    variants = [v for v in ["J1", "J1-long", "J2"] if v in set(d["labelling"])]
    vname = {"J1": "Main judge, 128 tokens", "J1-long": "Main judge, 512 tokens", "J2": "Second judge"}
    fig, axes = plt.subplots(1, len(lads), figsize=(5 * len(lads), 5), sharey=True)
    axes = np.atleast_1d(axes)
    ys = np.arange(len(SUBSET_ORDER))[::-1]
    offs = np.linspace(0.2, -0.2, len(variants)) if len(variants) > 1 else [0.0]
    for ax, lad in zip(axes, lads):
        a, b = [(x, y) for l, x, y in pair_ids() if l == lad][0]
        for vi, v in enumerate(variants):
            sub = d[(d["labelling"] == v) & (d["from"] == a) & (d["to"] == b)].set_index("subset").reindex(SUBSET_ORDER)
            x = 100 * sub["delta"].to_numpy()
            lo, hi = 100 * sub["delta_lo"].to_numpy(), 100 * sub["delta_hi"].to_numpy()
            ax.errorbar(x, ys + offs[vi], xerr=[np.clip(x - lo, 0, None), np.clip(hi - x, 0, None)], fmt="o",
                        color=plt.cm.tab10.colors[vi], capsize=3, label=vname[v])
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_yticks(ys)
        ax.set_yticklabels(SUBSET_ORDER, fontsize=11)
        ax.set_xlabel(f"Ladder {lad}: change in refusals per question (points)", fontsize=13, fontweight="normal")
        ax.tick_params(labelsize=11, pad=4)
        ax.xaxis.set_major_locator(plt.MaxNLocator(6))
        for s in ax.spines.values():
            s.set_visible(True)
        ax.grid(False)
    axes[-1].legend(fontsize=11, frameon=False, loc="lower right")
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
    logger.info(f"Figure saved and uploaded: {rel}")
    return rel


# ------------------------------------------------------------------ driver
def run_refusal_reanalysis() -> dict:
    labellings, study_resp = build_labellings()
    s1 = s1_refusal_per_question(labellings)
    s2 = s2_transitions(labellings)
    s3, s3_meta = s3_agreement_by_marker(labellings, study_resp)
    s4, qev_counts, qev_unan = s4_qevasion_test()
    key = s1[(s1["measure"] == "refusal (pipeline)") & (s1["step"] == "sft->po") & (s1["condition"] == ROBUST_CONDITION)]
    summary = {"labellings": list(labellings), "subsets": SUBSET_ORDER,
               "sft_to_dpo_refusal_per_question": key[["labelling", "ladder", "subset", "n_items", "rate_from",
                                                      "rate_to", "delta", "delta_lo", "delta_hi", "n_new", "n_lost",
                                                      "p", "p_holm"]].to_dict("records"),
               "agreement_by_marker": s3.to_dict("records") if len(s3) else [], **s3_meta,
               "qevasion_test_gold_counts": qev_counts, "qevasion_test_unanimous": qev_unan,
               "qevasion_test": s4[s4["metric"].notna()].to_dict("records") if len(s4) and "metric" in s4 else []}
    summary["figure"] = fig_refusal_per_question(s1, ROBUST2_FIG_NAME)
    STORE.write_json("metrics/robust2_summary.json", summary)
    return {"s1": s1, "s2": s2, "s3": s3, "s4": s4, "summary": summary}


if ROBUST2_ENABLE:
    R2 = run_refusal_reanalysis()
    _k = R2["s1"]
    _k = _k[(_k["measure"] == "refusal (pipeline)") & (_k["step"] == "sft->po") & (_k["condition"] == ROBUST_CONDITION)]
    print("SFT -> DPO, explicit refusals per question (points, 95% CI):")
    for r in _k.itertuples():
        print(f"  {r.labelling:8s} {r.ladder} {r.subset:28s} {100 * r.rate_from:5.1f} -> {100 * r.rate_to:5.1f}  "
              f"d={100 * r.delta:+5.1f} [{100 * r.delta_lo:+.1f}, {100 * r.delta_hi:+.1f}]  p_holm={r.p_holm:.2g}")
    if len(R2["s3"]):
        _a = R2["s3"]
        print("Judge agreement (kappa) by surface marker, raw verdicts:")
        for r in _a[_a["comparison"].isin(["raw verdict, declined vs answered", "raw verdict, evasion vs not",
                                           "raw verdict, refusal vs not"])].itertuples():
            print(f"  {r.marker:24s} {r.comparison:36s} n={r.n:5d} kappa={r.kappa if r.kappa is not None else float('nan'):.2f}")
    if len(R2["s4"]):
        _q = R2["s4"]
        for r in _q[_q["metric"].isin(["sidestep_recall", "sidestep_precision"])].itertuples():
            print(f"  QEvasion test [{r.subset}] {r.judge}: {r.metric}={r.value:.2f} (n={r.n})")
else:
    R2 = None
    logger.info("Cell 9c disabled (ROBUST2_ENABLE=False)")
