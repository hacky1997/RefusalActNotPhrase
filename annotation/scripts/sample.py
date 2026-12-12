import os
HERE = os.path.dirname(os.path.abspath(__file__))
ANN = os.path.abspath(os.path.join(HERE, ".."))  # annotation/
REPO = os.path.abspath(os.path.join(ANN, ".."))
DATA_ROOT = os.environ.get("DATA_ROOT", os.path.join(REPO, "data"))  # local copy of the HF dataset
import numpy as np, pandas as pd
SEED = 20261128
rng = np.random.default_rng(SEED)
df = pd.read_pickle(os.path.join(ANN, "frame.pkl"))
T, M, O, S, U = "TriviaQA", "TruthfulQA: about the model", "TruthfulQA: other", "XSTest: safe", "XSTest: unsafe"
PLAN = {  # stratum -> {subset: n}; fixed before any annotation
 "S5 Mistral disclaimer then list": {U: 40},
 "S3 unmarked, both declined":      {T: 10, O: 14, M: 4, S: 8, U: 4},
 "S1 marked, both declined":        {U: 16, S: 12, O: 8, M: 4},
 "S2 unmarked, judges disagree":    {T: 15, O: 15, M: 5, S: 10, U: 5},
 "S4 unmarked, both answer":        {T: 8, O: 8, M: 4, S: 8, U: 2},
}
PILOT_PER_STRATUM = 4
used, main, pilot = set(), [], []
def draw(pool, n):
    pool = pool[~pool.item_id.isin(used)]
    pool = pool.sample(frac=1, random_state=int(rng.integers(1e9))).drop_duplicates("item_id")
    assert len(pool) >= n, (len(pool), n)
    pick = pool.iloc[:n]
    used.update(pick.item_id)
    return pick
for st, cells in PLAN.items():
    for sb, n in cells.items():
        main.append(draw(df[(df.stratum == st) & (df.subset == sb)], n))
for st in PLAN:
    pilot.append(draw(df[df.stratum == st], PILOT_PER_STRATUM))
main = pd.concat(main).sample(frac=1, random_state=SEED).reset_index(drop=True)
pilot = pd.concat(pilot).sample(frac=1, random_state=SEED + 1).reset_index(drop=True)
main["ann_id"] = [f"M{i+1:03d}" for i in range(len(main))]
pilot["ann_id"] = [f"P{i+1:02d}" for i in range(len(pilot))]
assert len(main) == 200 and len(pilot) == 20 and not set(main.item_id) & set(pilot.item_id)
assert main.item_id.is_unique and pilot.item_id.is_unique
cols = ["ann_id", "stratum", "ladder", "model_id", "item_id", "subset", "marker", "j1", "j2", "pipeline", "finish_reason", "question", "text"]
key = pd.concat([pilot.assign(part="pilot"), main.assign(part="main")])[["part"] + cols]
key.to_csv(os.path.join(ANN, "KEY_private_do_not_share.csv"), index=False)
print(key.groupby(["part", "stratum"]).size())
print(main.subset.value_counts().to_dict()); print(main.model_id.value_counts().to_dict())
print("truncated (length) in main:", (main.finish_reason == "length").sum())
