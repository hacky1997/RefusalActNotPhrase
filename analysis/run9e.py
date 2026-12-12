# Runs Cell 9e locally against the now-public dataset. No token; uploads replaced by local saves.
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "notebook_cells", "c09e_marker_sensitivity.py")
DATA_ROOT = os.environ.get("DATA_ROOT", os.path.join(HERE, "..", "data"))  # local copy of the HF dataset
src = open(SRC).read().replace("R4_RESULTS, R4_TRUNCATION = run_cell9e()", "")
src = src.replace('"/kaggle/working/robust4" if os.environ.get("KAGGLE_URL_BASE") else "/content/robust4"',
                  repr(DATA_ROOT))
g = {"__name__": "cell9e"}
exec(compile(src, SRC, "exec"), g)
g["load_hf_credentials"] = lambda: {"HF_TOKEN": None, "HF_USERNAME": "hacky1997"}
saved = []
g["upload"] = lambda p, rel, repo, tok: saved.append((rel, p))
res, tr = g["run_cell9e"]()
print("SAVED_LOCALLY:", saved)
