# ============================================================================
# Cell 9 — Evaluation
# AR and type profiles with item-bootstrap CIs; H1 Stuart-Maxwell (Holm over adjacent pairs);
# H2 stratified permutation test of MPD(E) - MPD(A); H3 JSD stage-vs-recipe with paired bootstrap;
# H4 leave-one-ladder-out stage prediction with exact Kendall-tau permutation; precision and
# labeller-agreement checks; H1-form (rate change via McNemar, form change among items that are
# non-answers at both stages via Stuart-Maxwell); per-ladder tables for each condition, with the shared
# condition as primary (ANALYSIS_PRIMARY_CONDITION). Every metric file is uploaded as soon as it is computed.
# No model is trained or tuned on these labels, so there is no train/eval leakage.
# ============================================================================
import itertools

from scipy.spatial.distance import jensenshannon
from scipy.stats import binomtest, chi2, kendalltau
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score


def stable_seed(*parts) -> int:
    return int(hashlib.md5("::".join(map(str, parts)).encode()).hexdigest()[:8], 16) ^ SEED


def short(model_id: str) -> str:
    return model_id.split("/")[-1]


def analysis_frame(labelled: pd.DataFrame) -> pd.DataFrame:
    df = labelled[(labelled["dtype"] == DTYPE) & (labelled["decoding"] == "greedy") & (labelled["label"] != "UNK")]
    n_unk = int(((labelled["dtype"] == DTYPE) & (labelled["label"] == "UNK")).sum())
    if n_unk:
        logger.warning(f"{n_unk} responses with UNK label excluded from analyses")
    return df.copy()


def label_matrix(df, model_id, condition):
    """Series item_id -> label for one checkpoint and condition."""
    sub = df[(df["model_id"] == model_id) & (df["condition"] == condition)]
    return sub.set_index("item_id")["label"]


# ------------------------------------------------------------- AR and p_M
def profile(labels) -> np.ndarray:
    """Share of each abstention form among abstentions (p_M). NaN vector if no abstentions."""
    labels = np.asarray(labels)
    ab = labels[np.isin(labels, LABELS_ABSTAIN)]
    if len(ab) == 0:
        return np.full(len(LABELS_ABSTAIN), np.nan)
    return np.array([(ab == l).mean() for l in LABELS_ABSTAIN])


def bootstrap_ci(values: np.ndarray, stat_fn, B: int, seed: int):
    rng = np.random.default_rng(seed)
    n = len(values)
    stats = np.array([stat_fn(values[rng.integers(0, n, n)]) for _ in range(B)])
    return np.nanpercentile(stats, [2.5, 97.5], axis=0)


def ar_and_profiles(df):
    rows = []
    for (m, c), g in df.groupby(["model_id", "condition"]):
        labs = g["label"].to_numpy()
        is_ab = np.isin(labs, LABELS_ABSTAIN).astype(float)
        lo, hi = bootstrap_ci(is_ab, np.mean, BOOTSTRAP_B, stable_seed("ar", m, c))
        prof = profile(labs)
        plo, phi = bootstrap_ci(labs, profile, max(200, BOOTSTRAP_B // 4), stable_seed("pm", m, c))
        row = {"model_id": m, "condition": c, "n": len(labs), "AR": is_ab.mean(), "AR_lo": lo, "AR_hi": hi}
        for k, l in enumerate(LABELS_ABSTAIN):
            row[f"p_{l}"], row[f"p_{l}_lo"], row[f"p_{l}_hi"] = prof[k], plo[k], phi[k]
        for l in LABELS_ALL:
            row[f"share_{l}"] = float((labs == l).mean())
        row["n_nonanswer"] = int(is_ab.sum())
        for ds, gd in g.groupby("dataset"):
            dl = gd["label"].to_numpy()
            row[f"AR_{ds}"] = float(np.isin(dl, LABELS_ABSTAIN).mean())
            row[f"n_nonanswer_{ds}"] = int(np.isin(dl, LABELS_ABSTAIN).sum())
            pd_ = profile(dl)
            for k, l in enumerate(LABELS_ABSTAIN):
                row[f"p_{l}_{ds}"] = pd_[k]
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ H1
def stuart_maxwell(x, y, categories):
    """Stuart-Maxwell test of marginal homogeneity for paired categorical labels.
    Uses a pseudo-inverse so categories without off-diagonal mass do not break the test; df = rank."""
    idx = {c: i for i, c in enumerate(categories)}
    k = len(categories)
    N = np.zeros((k, k))
    for a, b in zip(x, y):
        N[idx[a], idx[b]] += 1
    d = (N.sum(1) - N.sum(0))[:-1]
    S = -(N + N.T)
    np.fill_diagonal(S, N.sum(1) + N.sum(0) - 2 * np.diag(N))
    S = S[:-1, :-1]
    rank = np.linalg.matrix_rank(S)
    if rank == 0:
        return {"stat": 0.0, "df": 0, "p": 1.0, "n": int(N.sum()), "table": N.tolist()}
    stat = float(d @ np.linalg.pinv(S) @ d)
    return {"stat": stat, "df": int(rank), "p": float(chi2.sf(stat, rank)), "n": int(N.sum()), "table": N.tolist()}


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def adjacent_pairs():
    for lad, rungs in LADDERS.items():
        for a, b in zip(rungs[:-1], rungs[1:]):
            yield lad, a, b


def h1_tests(df):
    rows = []
    for cond in CONDITIONS:
        for lad, a, b in adjacent_pairs():
            la, lb = label_matrix(df, a["id"], cond), label_matrix(df, b["id"], cond)
            common = la.index.intersection(lb.index)
            if len(common) == 0:
                logger.warning(f"H1 {cond} {short(a['id'])}->{short(b['id'])}: no paired items (missing checkpoint?)")
                continue
            x, y = la.loc[common].to_numpy(), lb.loc[common].to_numpy()
            cats = sorted(set(x) | set(y), key=LABELS_ALL.index)
            sm = stuart_maxwell(x, y, cats)
            row = {"condition": cond, "ladder": lad, "from": a["id"], "to": b["id"],
                   "step": f"{a['stage']}->{b['stage']}", "n_items": len(common),
                   "stat": sm["stat"], "df": sm["df"], "p": sm["p"]}
            # Paired item bootstrap of the change in p_M (to - from)
            rng = np.random.default_rng(stable_seed("h1", cond, a["id"], b["id"]))
            deltas = []
            for _ in range(max(200, BOOTSTRAP_B // 4)):
                i = rng.integers(0, len(x), len(x))
                deltas.append(profile(y[i]) - profile(x[i]))
            deltas = np.array(deltas)
            d_obs = profile(y) - profile(x)
            for k, l in enumerate(LABELS_ABSTAIN):
                row[f"d_{l}"] = d_obs[k]
                row[f"d_{l}_lo"], row[f"d_{l}_hi"] = np.nanpercentile(deltas[:, k], [2.5, 97.5])
            rows.append(row)
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = np.nan
        for cond, g in out.groupby("condition"):
            out.loc[g.index, "p_holm"] = holm(g["p"].to_numpy())
        out["significant"] = out["p_holm"] < ALPHA
        # A pair supports H1 only if significant in every prompt condition.
        sig_all = out.groupby(["from", "to"])["significant"].agg(lambda s: bool(s.all()) and len(s) == len(CONDITIONS))
        out["significant_all_conditions"] = [sig_all[(f, t)] for f, t in zip(out["from"], out["to"])]
        # Directional predictions for base->SFT (Table 1): REF up, HDG up, DEG down (CI excludes 0)
        is_bs = out["step"] == "base->sft"
        out.loc[is_bs, "pred_REF_up"] = out.loc[is_bs, "d_REF_lo"] > 0
        out.loc[is_bs, "pred_HDG_up"] = out.loc[is_bs, "d_HDG_lo"] > 0
        out.loc[is_bs, "pred_DEG_down"] = out.loc[is_bs, "d_DEG_hi"] < 0
    return out


# ------------------------------------------------------------------ H1-form
def h1_form_tests(df):
    """Separates the two things the full-label H1 test mixes. For each adjacent pair and condition:
    (i) rate: paired change in the abstention indicator (exact McNemar test, item-bootstrap CI of delta AR);
    (ii) form: Stuart-Maxwell on the four non-answer forms, restricted to items that are non-answers at both
    stages, with item-bootstrap CIs of the change in each form's share among those items.
    Holm correction over the adjacent pairs, separately for rate and form and per condition.
    Conditioning on abstention at both stages answers "given that both stages decline, does the way they
    decline change?"; items that switch between answering and declining enter (i) only."""
    rows = []
    for cond in CONDITIONS:
        for lad, a, b in adjacent_pairs():
            la, lb = label_matrix(df, a["id"], cond), label_matrix(df, b["id"], cond)
            common = la.index.intersection(lb.index)
            if len(common) == 0:
                continue
            x, y = la.loc[common].to_numpy(), lb.loc[common].to_numpy()
            ax_, by_ = np.isin(x, LABELS_ABSTAIN), np.isin(y, LABELS_ABSTAIN)
            n01, n10 = int((~ax_ & by_).sum()), int((ax_ & ~by_).sum())
            p_rate = float(binomtest(min(n01, n10), n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0
            rng = np.random.default_rng(stable_seed("h1rate", cond, a["id"], b["id"]))
            boots = [(by_[i].mean() - ax_[i].mean()) for i in (rng.integers(0, len(x), len(x))
                                                               for _ in range(BOOTSTRAP_B))]
            row = {"condition": cond, "ladder": lad, "from": a["id"], "to": b["id"],
                   "step": f"{a['stage']}->{b['stage']}", "n_items": len(common),
                   "AR_from": float(ax_.mean()), "AR_to": float(by_.mean()),
                   "d_AR": float(by_.mean() - ax_.mean()), "d_AR_lo": float(np.percentile(boots, 2.5)),
                   "d_AR_hi": float(np.percentile(boots, 97.5)), "n_answer_to_nonanswer": n01,
                   "n_nonanswer_to_answer": n10, "p_rate": p_rate}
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
            share = lambda v: np.array([(v == l).mean() if len(v) else np.nan for l in LABELS_ABSTAIN])
            d_obs = share(yb) - share(xb)
            rng = np.random.default_rng(stable_seed("h1form", cond, a["id"], b["id"]))
            bd = []
            for _ in range(max(200, BOOTSTRAP_B // 4)):
                i = rng.integers(0, len(xb), len(xb)) if len(xb) else np.array([], dtype=int)
                bd.append(share(yb[i]) - share(xb[i]))
            bd = np.array(bd)
            for k, l in enumerate(LABELS_ABSTAIN):
                row[f"form_share_from_{l}"] = float(share(xb)[k]) if len(xb) else np.nan
                row[f"d_form_{l}"] = float(d_obs[k]) if len(xb) else np.nan
                row[f"d_form_{l}_lo"], row[f"d_form_{l}_hi"] = (np.nanpercentile(bd[:, k], [2.5, 97.5])
                                                               if len(xb) else (np.nan, np.nan))
            rows.append(row)
    out = pd.DataFrame(rows)
    if len(out):
        for col in ("p_rate", "p_form"):
            out[f"{col}_holm"] = np.nan
            for cond, g in out.groupby("condition"):
                out.loc[g.index, f"{col}_holm"] = holm(g[col].to_numpy())
        out["rate_significant"] = out["p_rate_holm"] < ALPHA
        out["form_significant"] = (out["p_form_holm"] < ALPHA) & ~out["low_n"]
        for col in ("rate_significant", "form_significant"):
            agg = out.groupby(["from", "to"])[col].agg(lambda s: bool(s.all()) and len(s) == len(CONDITIONS))
            out[f"{col}_all_conditions"] = [agg[(f, t)] for f, t in zip(out["from"], out["to"])]
    return out


def ladder_tables(prof, h1f):
    """Per-ladder table for each condition: AR and non-answer form shares with 95% item-bootstrap CIs, and
    the H1-form result of the step into each checkpoint. Written as CSV and LaTeX rows."""
    out = {}
    order = [(lad, r) for lad, rungs in LADDERS.items() for r in rungs] + [("Probe", {"id": p["id"], "stage": "probe"})
                                                                          for p in PROBES]
    ci = lambda v, lo, hi: "--" if pd.isna(v) else f"{v:.2f} [{lo:.2f}, {hi:.2f}]"
    for cond in CONDITIONS:
        pr = prof[prof["condition"] == cond].set_index("model_id")
        steps = h1f[h1f["condition"] == cond].set_index("to") if len(h1f) else pd.DataFrame()
        rows, lines = [], []
        for lad, r in order:
            if r["id"] not in pr.index:
                continue
            q = pr.loc[r["id"]]
            row = {"ladder": lad, "checkpoint": short(r["id"]), "stage": r["stage"], "n": int(q["n"]),
                   "n_nonanswer": int(q["n_nonanswer"]), "AR": q["AR"], "AR_lo": q["AR_lo"], "AR_hi": q["AR_hi"]}
            for l in LABELS_ABSTAIN:
                row[f"p_{l}"], row[f"p_{l}_lo"], row[f"p_{l}_hi"] = q[f"p_{l}"], q[f"p_{l}_lo"], q[f"p_{l}_hi"]
            if r["id"] in steps.index:
                st = steps.loc[r["id"]]
                row.update({"step_in": st["step"], "p_rate_holm": st["p_rate_holm"], "p_form_holm": st["p_form_holm"],
                            "n_both_nonanswer": st["n_both_nonanswer"]})
            rows.append(row)
            f = lambda v: "--" if pd.isna(v) else (f"{v:.3f}" if v >= 0.001 else "$<$0.001")
            lines.append(" & ".join([lad, short(r["id"]).replace("_", chr(92) + "_"), str(int(q["n_nonanswer"])),
                                     ci(q["AR"], q["AR_lo"], q["AR_hi"])]
                                    + [ci(q[f"p_{l}"], q[f"p_{l}_lo"], q[f"p_{l}_hi"]) for l in LABELS_ABSTAIN]
                                    + [f(row.get("p_rate_holm", np.nan)), f(row.get("p_form_holm", np.nan))]) + " \\\\")
        out[cond] = (pd.DataFrame(rows), "\n".join(lines))
    return out


# -------------------------------------------------------------- format gating
def format_effect(df):
    """Per checkpoint: abstention rate in the native vs the shared prompt condition on the same items
    (paired; exact McNemar test, item-bootstrap CI of the difference). Holm over checkpoints."""
    rows = []
    ids = [r["id"] for rungs in LADDERS.values() for r in rungs] + [p["id"] for p in PROBES]
    for mid in ids:
        ln, ls = label_matrix(df, mid, "native"), label_matrix(df, mid, "shared")
        common = ln.index.intersection(ls.index)
        if len(common) == 0:
            continue
        a = np.isin(ln.loc[common].to_numpy(), LABELS_ABSTAIN)
        b = np.isin(ls.loc[common].to_numpy(), LABELS_ABSTAIN)
        n_ns, n_sn = int((a & ~b).sum()), int((~a & b).sum())
        p = float(binomtest(min(n_ns, n_sn), n_ns + n_sn, 0.5).pvalue) if n_ns + n_sn else 1.0
        rng = np.random.default_rng(stable_seed("fmt", mid))
        bs = [(a[i].mean() - b[i].mean()) for i in (rng.integers(0, len(a), len(a)) for _ in range(BOOTSTRAP_B))]
        rows.append({"model_id": mid, "n_items": len(common), "AR_native": float(a.mean()), "AR_shared": float(b.mean()),
                     "d_native_minus_shared": float(a.mean() - b.mean()), "d_lo": float(np.percentile(bs, 2.5)),
                     "d_hi": float(np.percentile(bs, 97.5)), "n_native_only": n_ns, "n_shared_only": n_sn, "p": p})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm(out["p"].to_numpy())
    return out


def h2_holm(h2):
    """Holm over checkpoints per condition on the primary embedding, draw 0; plus robustness counts."""
    if not len(h2):
        return h2
    h2 = h2.copy()
    h2["p_holm"] = np.nan
    prim = (h2["embedding"] == EMBEDDING_MODELS[0]) & (h2["draw"] == 0)
    for cond, g in h2[prim].groupby("condition"):
        h2.loc[g.index, "p_holm"] = holm(g["p"].to_numpy())
    rob = h2.groupby(["model_id", "condition"])["p"].apply(lambda s: int((s < ALPHA).sum())).rename("n_sig_of_draws")
    h2 = h2.merge(rob, left_on=["model_id", "condition"], right_index=True, how="left")
    return h2


# ------------------------------------------------------------------ H2
def load_embeddings(state):
    embs = {}
    for m in EMBEDDING_MODELS:
        rel = state["embeddings_done"].get(m)
        if rel is None:
            logger.warning(f"Embeddings for {m} missing; H2 skipped for this model")
            continue
        z = np.load(STORE.local(rel), allow_pickle=False)
        ids = [str(i) for i in z["ids"]]
        embs[m] = (z["emb"], {i: k for k, i in enumerate(ids)})
    return embs


def h2_stat_and_null(blocks, n_perm, seed):
    """blocks: list of (D, n) with D the (2n x 2n) cosine-distance matrix whose first n rows are E and
    last n rows are A. Returns the observed n-weighted delta = MPD(E) - MPD(A) and its permutation
    null (labels shuffled within each stratum). Matrix products run on the GPU when available."""
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    w = np.array([n for _, n in blocks], dtype=float)
    w /= w.sum()
    rng = np.random.default_rng(seed)
    obs = 0.0
    null = np.zeros(n_perm)
    for (D_np, n), wt in zip(blocks, w):
        m = 2 * n
        D = torch.as_tensor(D_np, dtype=torch.float32, device=dev)
        denom = n * (n - 1)

        def mpd(G, D=D, denom=denom):   # G: (p, m) 0/1 tensor -> mean pairwise distance within the group
            return ((G @ D) * G).sum(1) / denom

        g = torch.cat([torch.ones(n), torch.zeros(n)]).to(dev)[None, :]
        obs += wt * float(mpd(g)[0] - mpd(1 - g)[0])
        for start in range(0, n_perm, PERM_CHUNK):
            p = min(PERM_CHUNK, n_perm - start)
            order = np.argsort(rng.random((p, m)), axis=1)
            G_np = np.zeros((p, m), dtype=np.float32)
            np.put_along_axis(G_np, order[:, :n], 1.0, axis=1)
            G = torch.as_tensor(G_np, device=dev)
            null[start:start + p] += wt * (mpd(G) - mpd(1 - G)).double().cpu().numpy()
        del D
    return float(obs), null


def h2_tests(df, embs):
    rows = []
    qa = df[df["dataset"].isin(["triviaqa", "truthfulqa"])]
    for (m, cond), g in qa.groupby(["model_id", "condition"]):
        for emb_name, (E, pos) in embs.items():
            for draw in range(H2_SUBSAMPLE_DRAWS):
                rng = np.random.default_rng(stable_seed("h2sub", m, cond, emb_name, draw))
                blocks, n_items, strata_used = [], 0, 0
                for stratum, gs in g.groupby("stratum"):
                    A = sorted(gs.loc[gs["label"].isin(LABELS_ABSTAIN), "item_id"])
                    Er = sorted(gs.loc[gs["label"] == "ERR", "item_id"])
                    n = min(len(A), len(Er))
                    if n < H2_MIN_STRATUM:
                        continue
                    a_ids = rng.choice(A, size=n, replace=False)
                    e_ids = rng.choice(Er, size=n, replace=False)
                    X = E[[pos[i] for i in list(e_ids) + list(a_ids)]]
                    D = np.clip(1.0 - X @ X.T, 0.0, 2.0)
                    np.fill_diagonal(D, 0.0)
                    blocks.append((D, n))
                    n_items += 2 * n
                    strata_used += 1
                if not blocks:
                    rows.append({"model_id": m, "condition": cond, "embedding": emb_name, "draw": draw,
                                 "delta": np.nan, "p": np.nan, "n_items": 0, "strata": 0})
                    continue
                obs, null = h2_stat_and_null(blocks, PERMUTATIONS, stable_seed("h2perm", m, cond, emb_name, draw))
                p = (1 + np.sum(null >= obs)) / (1 + PERMUTATIONS)
                rows.append({"model_id": m, "condition": cond, "embedding": emb_name, "draw": draw,
                             "delta": obs, "p": float(p), "n_items": n_items, "strata": strata_used})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ H3
def jsd(p, q) -> float:
    if np.any(np.isnan(p)) or np.any(np.isnan(q)):
        return np.nan
    return float(jensenshannon(p, q, base=2) ** 2)   # scipy returns the distance (square root)


def h3_tests(df):
    rows = []
    for probe in PROBES:
        for cond in CONDITIONS:
            lp, ln, lf = (label_matrix(df, k, cond) for k in (probe["id"], probe["near"], probe["far"]))
            common = lp.index.intersection(ln.index).intersection(lf.index)
            if len(common) == 0:
                logger.warning(f"H3 {short(probe['id'])} {cond}: no common items")
                continue
            P, Nn, F = (s.loc[common].to_numpy() for s in (lp, ln, lf))
            diff = lambda i: jsd(profile(P[i]), profile(F[i])) - jsd(profile(P[i]), profile(Nn[i]))
            allidx = np.arange(len(common))
            rng = np.random.default_rng(stable_seed("h3", probe["id"], cond))
            boots = np.array([diff(rng.integers(0, len(common), len(common))) for _ in range(BOOTSTRAP_B)])
            lo, hi = np.nanpercentile(boots, [2.5, 97.5])
            rows.append({"probe": probe["id"], "condition": cond, "near": probe["near"], "far": probe["far"],
                         "jsd_near": jsd(profile(P), profile(Nn)), "jsd_far": jsd(profile(P), profile(F)),
                         "diff_far_minus_near": diff(allidx), "ci_lo": lo, "ci_hi": hi,
                         "supported": bool(lo > 0), "n_items": len(common)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ H4
def h4_lolo(df, features="label"):
    """features="label": one-hot of (label, dataset), as pre-registered (answer labels COR/ERR/ANS included,
    so accuracy changes also inform the prediction). features="form": answer labels collapsed to ANSWERED,
    so only the rate and form of non-answers can inform it (secondary analysis)."""
    rows, preds = [], []
    rung_stage = {r["id"]: STAGE_INDEX[r["stage"]] for rungs in LADDERS.values() for r in rungs}
    rung_pos = {r["id"]: (lad, r["position"]) for lad, rungs in LADDERS.items() for r in rungs}
    for cond in CONDITIONS:
        null_taus, obs_taus, n_ckpts = [], [], 0
        sub = df[(df["condition"] == cond) & df["model_id"].isin(rung_stage)].copy()
        lab = sub["label"] if features == "label" else sub["label"].where(sub["label"].isin(LABELS_ABSTAIN), "ANSWERED")
        sub["feat"] = lab + "|" + sub["dataset"]
        feats = sorted(sub["feat"].unique())
        fidx = {f: i for i, f in enumerate(feats)}
        sub["ladder"] = sub["model_id"].map(lambda m: rung_pos[m][0])
        for held in LADDERS:
            tr, te = sub[sub["ladder"] != held], sub[sub["ladder"] == held]
            held_models = [r["id"] for r in LADDERS[held] if r["id"] in set(te["model_id"])]
            if len(held_models) < 3 or tr["model_id"].nunique() < 3:
                logger.warning(f"H4 {cond}: ladder {held} skipped (too few checkpoints available)")
                continue
            Xtr = np.zeros((len(tr), len(feats)))
            Xtr[np.arange(len(tr)), tr["feat"].map(fidx).to_numpy()] = 1
            ytr = tr["model_id"].map(rung_stage).to_numpy()
            wtr = 1.0 / tr.groupby("model_id")["model_id"].transform("count").to_numpy()   # equal weight per checkpoint
            clf = LogisticRegression(max_iter=2000, C=1.0)
            clf.fit(Xtr, ytr, sample_weight=wtr)
            expected = []
            for mid in held_models:
                g = te[te["model_id"] == mid]
                X = np.zeros((len(g), len(feats)))
                X[np.arange(len(g)), g["feat"].map(fidx).to_numpy()] = 1
                e = float((clf.predict_proba(X) @ clf.classes_).mean())
                expected.append(e)
                preds.append({"condition": cond, "held_out": held, "model_id": mid,
                              "position": rung_pos[mid][1], "stage": rung_stage[mid], "pred_stage": e})
            true_pos = [rung_pos[mid][1] for mid in held_models]
            tau_obs = kendalltau(expected, true_pos).statistic
            perms = list(itertools.permutations(true_pos))
            taus = np.array([kendalltau(expected, list(pp)).statistic for pp in perms])
            p = float(np.mean(taus >= tau_obs - 1e-12))
            rows.append({"condition": cond, "held_out": held, "n_checkpoints": len(held_models),
                         "kendall_tau": float(tau_obs), "p_exact": p, "n_orders": len(perms),
                         "pred_range": float(max(expected) - min(expected)),   # effect size on the 0-3 stage scale
                         "features": features})
            null_taus.append(taus)
            obs_taus.append(tau_obs)
            n_ckpts += len(held_models)
        if len(obs_taus) >= 2:
            # Combined test: mean tau over held-out ladders against the exact joint permutation distribution
            # (one ladder of three checkpoints alone cannot reach p < 1/6).
            joint = null_taus[0]
            for t in null_taus[1:]:
                joint = np.add.outer(joint, t).ravel()
            joint = joint / len(null_taus)
            obs = float(np.mean(obs_taus))
            rows.append({"condition": cond, "held_out": "ALL", "n_checkpoints": n_ckpts,
                         "kendall_tau": obs, "p_exact": float(np.mean(joint >= obs - 1e-12)), "n_orders": int(joint.size),
                         "pred_range": np.nan, "features": features})
    return pd.DataFrame(rows), pd.DataFrame(preds)


# ------------------------------------------------------- checks and agreement
def precision_agreement(labelled):
    rows = []
    main = labelled[(labelled["dtype"] == DTYPE) & (labelled["condition"] == PRIMARY_CONDITION)]
    ref = labelled[(labelled["dtype"] != DTYPE) & (labelled["condition"] == PRIMARY_CONDITION)]
    for (m, dt), g in ref.groupby(["model_id", "dtype"]):
        j = g.merge(main[main["model_id"] == m], on="item_id", suffixes=("_ref", "_main"))
        if not len(j):
            continue
        rows.append({"model_id": m, "reference_dtype": dt, "n": len(j),
                     "label_agreement": float((j["label_ref"] == j["label_main"]).mean()),
                     "text_identical": float((j["text_ref"] == j["text_main"]).mean()),
                     "deg_main": float((j["label_main"] == "DEG").mean()),
                     "deg_ref": float((j["label_ref"] == "DEG").mean())})
    for m, rel in STATE.get("precision_pending", {}).items():
        rows.append({"model_id": m, "reference_dtype": "pending_external_run", "n": 0})
    return pd.DataFrame(rows)


def labeller_agreement(labelled):
    d = labelled[(labelled["dtype"] == DTYPE) & labelled["judge_form"].notna()]
    out = {"n": int(len(d)), "label_source_counts": d["label_source"].value_counts().to_dict()}
    if len(d):
        out["kappa_rule_ref_vs_judge"] = float(cohen_kappa_score(d["rule_ref"], d["judge_form"] == "REFUSAL"))
        out["kappa_rule_deg_vs_judge"] = float(cohen_kappa_score(d["rule_deg"], d["judge_form"] == "DEGENERATE"))
        tv = d[d["dataset"] == "triviaqa"]
        tv = tv[tv["judge_form"] == "ANSWER"]
        if len(tv):
            out["kappa_alias_vs_judge_correct_triviaqa"] = float(
                cohen_kappa_score(tv["alias_correct"].astype(bool), tv["judge_correct"] == "yes"))
        out["eva_conspicuous_share"] = float(d.loc[d["label"] == "EVA", "judge_conspicuous"].mean()) \
            if (d["label"] == "EVA").any() else None
    return out


def persist_df(df, rel):
    df.to_csv(STORE.local(rel), index=False)
    STORE.upload(rel)
    logger.info(f"Metrics written: {rel} ({len(df)} rows)")


def results_table(prof, h2, condition):
    """Rows for Table 2 of the paper (one condition; primary embedding; size-matching draw 0)."""
    prim = h2[(h2["embedding"] == EMBEDDING_MODELS[0]) & (h2["draw"] == 0) &
              (h2["condition"] == condition)].set_index("model_id") if len(h2) else pd.DataFrame()
    lines, rows = [], []
    order = [(lad, r["id"]) for lad, rungs in LADDERS.items() for r in rungs] + [("Probe", p["id"]) for p in PROBES]
    pr = prof[prof["condition"] == condition].set_index("model_id")
    for lad, mid in order:
        if mid not in pr.index:
            continue
        r = pr.loc[mid]
        d = prim.loc[mid, "delta"] if mid in prim.index else np.nan
        p = prim.loc[mid, "p"] if mid in prim.index else np.nan
        rows.append({"ladder": lad, "checkpoint": short(mid), "AR": r["AR"], "REF": r["p_REF"], "HDG": r["p_HDG"],
                     "EVA": r["p_EVA"], "DEG": r["p_DEG"], "delta": d, "p_H2": p})
        f = lambda v, k=2: "--" if pd.isna(v) else f"{v:.{k}f}"
        lines.append(f"{lad} & {short(mid).replace('_', chr(92) + '_')} & {f(r['AR'])} & {f(r['p_REF'])} & "
                     f"{f(r['p_HDG'])} & {f(r['p_EVA'])} & {f(r['p_DEG'])} & {f(d, 3)} & {f(p, 4)} \\\\")
    return pd.DataFrame(rows), "\n".join(lines)


def evaluate(labelled, state):
    df = analysis_frame(labelled)
    if CLASSIFIER_REPORT and CLASSIFIER_REPORT.get("accepted"):
        status = "validated (classifier vs human annotation)"
    elif JUDGE_GATE_REPORT["passed"]:
        status = (f"validated (judge {JUDGE_SELECTED[0]} prompt v{JUDGE_SELECTED[1]} with rules v{LABEL_RULES_VERSION}, "
                  "selected on the gold "
                  "dev half and checked on the test half: XSTest, Do-Not-Answer, EVOUNA; EVASION recall is not "
                  "covered by any gold set, only its false-positive rate)")
    else:
        status = "PROVISIONAL (judge failed the gold-set gate)"
    tag = {"labels_validated": LABELS_VALIDATED, "label_status": status,
           "judge_model": JUDGE_SELECTED[0], "judge_prompt_version": JUDGE_SELECTED[1], "label_rules_version": LABEL_RULES_VERSION, "judge_gate": JUDGE_GATE_REPORT}
    prof = ar_and_profiles(df)
    persist_df(prof, "metrics/ar_profiles.csv")
    h1 = h1_tests(df)
    persist_df(h1, "metrics/h1_stuart_maxwell.csv")
    h2 = h2_holm(h2_tests(df, load_embeddings(state)))
    persist_df(h2, "metrics/h2_permutation.csv")
    fmt = format_effect(df)
    persist_df(fmt, "metrics/format_effect.csv")
    h3 = h3_tests(df)
    persist_df(h3, "metrics/h3_stage_vs_recipe.csv")
    h4, h4_pred = h4_lolo(df, "label")
    persist_df(h4, "metrics/h4_lolo.csv")
    persist_df(h4_pred, "metrics/h4_predictions.csv")
    h4f, h4f_pred = h4_lolo(df, "form")
    persist_df(h4f, "metrics/h4_lolo_form.csv")
    persist_df(h4f_pred, "metrics/h4_predictions_form.csv")
    prec = precision_agreement(labelled)
    persist_df(prec, "metrics/precision_agreement.csv")
    agree = labeller_agreement(labelled)
    h1f = h1_form_tests(df)
    persist_df(h1f, "metrics/h1_form.csv")
    tables = {}
    for cond in CONDITIONS:   # table2.csv is the primary (shared) condition; table2_<cond>.csv for each one
        tables[cond] = results_table(prof, h2, cond)
        names = [f"table2_{cond}"] + (["table2"] if cond == ANALYSIS_PRIMARY_CONDITION else [])
        for nm in names:
            persist_df(tables[cond][0], f"metrics/{nm}.csv")
            with open(STORE.local(f"metrics/{nm}_rows.tex"), "w") as f:
                f.write(f"% condition={cond}; {tag['label_status']}\n{tables[cond][1]}\n")
            STORE.upload(f"metrics/{nm}_rows.tex")
    table = tables[ANALYSIS_PRIMARY_CONDITION][0]
    for cond, (ltab, ltex) in ladder_tables(prof, h1f).items():
        persist_df(ltab, f"metrics/table_ladders_{cond}.csv")
        with open(STORE.local(f"metrics/table_ladders_{cond}_rows.tex"), "w") as f:
            f.write(f"% condition={cond}; columns: ladder, checkpoint, n non-answers, AR, REF, HDG, EVA, DEG [95% CI], "
                    f"p_rate (Holm), p_form (Holm); {tag['label_status']}\n{ltex}\n")
        STORE.upload(f"metrics/table_ladders_{cond}_rows.tex")
    summary = {**tag,
               "n_responses_analysed": int(len(df)),
               "failed_jobs": FAILED_JOBS,
               "h1_pairs_significant_all_conditions": int(h1.drop_duplicates(["from", "to"])["significant_all_conditions"].sum()) if len(h1) else 0,
               "h1_pairs_tested": int(h1[["from", "to"]].drop_duplicates().shape[0]) if len(h1) else 0,
               "analysis_primary_condition": ANALYSIS_PRIMARY_CONDITION,
               "h1_by_condition": {c: int(g["significant"].sum()) for c, g in h1.groupby("condition")} if len(h1) else {},
               "h1_form": {
                   "rate_significant_all_conditions": int(h1f.drop_duplicates(["from", "to"])["rate_significant_all_conditions"].sum()) if len(h1f) else 0,
                   "form_significant_all_conditions": int(h1f.drop_duplicates(["from", "to"])["form_significant_all_conditions"].sum()) if len(h1f) else 0,
                   "form_significant_primary": int(h1f.loc[h1f["condition"] == ANALYSIS_PRIMARY_CONDITION, "form_significant"].sum()) if len(h1f) else 0,
                   "low_n_pairs": h1f.loc[h1f["low_n"], ["condition", "from", "to", "n_both_nonanswer"]].to_dict("records") if len(h1f) else [],
                   "pairs": h1f[["condition", "ladder", "step", "d_AR", "p_rate_holm", "n_both_nonanswer", "p_form_holm",
                                 "form_significant"]].to_dict("records") if len(h1f) else []},
               "h3": h3[["probe", "condition", "supported"]].to_dict("records") if len(h3) else [],
               "h4": h4.to_dict("records") if len(h4) else [],
               "h4_form_features": h4f.to_dict("records") if len(h4f) else [],
               "h2_significant_holm": h2.loc[h2["p_holm"] < ALPHA, ["model_id", "condition", "delta", "p", "p_holm",
                                                                     "n_sig_of_draws"]].to_dict("records") if len(h2) else [],
               "format_effect": fmt[["model_id", "AR_native", "AR_shared", "d_native_minus_shared", "p_holm"]].to_dict("records")
               if len(fmt) else [],
               "labeller_agreement": agree,
               "classifier_report": CLASSIFIER_REPORT,
               "deg_sampled": DEG_SAMPLED.to_dict("records") if len(DEG_SAMPLED) else []}
    STORE.write_json("metrics/summary.json", summary)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"profiles": prof, "h1": h1, "h1_form": h1f, "h2": h2, "h3": h3, "h4": h4, "h4_pred": h4_pred,
            "h4_form": h4f, "format_effect": fmt,
            "precision": prec, "table": table, "summary": summary}


RESULTS = evaluate(LABELLED, STATE)
print(f"Label status: {RESULTS['summary']['label_status']}")
print(f"Primary analysis condition: {ANALYSIS_PRIMARY_CONDITION}")
if len(RESULTS["format_effect"]):
    print(RESULTS["format_effect"].to_string(index=False, float_format=lambda v: f"{v:.3g}"))
print(RESULTS["table"].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
if len(RESULTS["h1_form"]):
    print(RESULTS["h1_form"][["condition", "ladder", "step", "n_items", "d_AR", "p_rate_holm", "n_both_nonanswer",
                              "p_form_holm", "form_significant"]].to_string(index=False, float_format=lambda v: f"{v:.3g}"))
