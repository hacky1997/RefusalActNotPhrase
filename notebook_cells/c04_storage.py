# ============================================================================
# Cell 4 — Storage and Repository Initialization
# ============================================================================
import json
import re
import shutil
import time
from datetime import datetime

from huggingface_hub import HfApi
from huggingface_hub.utils import EntryNotFoundError

SUBDIRS = ["checkpoints", "logs", "metrics", "figures", "outputs", "metadata"]


_TOKEN_RE = re.compile(r"hf_[A-Za-z0-9]{20,}")


def redact_secrets(text: str) -> str:
    """Remove secret values from any text before it is logged (Hub errors echo offending tokens)."""
    text = str(text)
    for v in SECRETS.values():
        if v and len(v) >= 8:
            text = text.replace(v, "***")
    return _TOKEN_RE.sub("hf_***", text)


def assert_no_secrets(path: str):
    """Refuse to upload a text file that contains a secret value or an HF token pattern."""
    if os.path.splitext(path)[1] not in (".json", ".jsonl", ".csv", ".txt", ".log", ".md", ".py"):
        return
    with open(path, encoding="utf-8", errors="ignore") as f:
        content = f.read()
    leaked = any(v and len(v) >= 8 and v in content for v in SECRETS.values()) or _TOKEN_RE.search(content)
    if leaked:
        raise ValueError(f"Refusing to upload {path}: it contains a secret or an HF token. "
                         "Delete the file and fix whatever wrote the secret into it.")


def upload_with_retry(upload_fn, max_retries=3, base_delay=5):
    for attempt in range(max_retries):
        try:
            upload_fn()
            return
        except Exception as e:
            wait = base_delay * (2 ** attempt)
            logger.warning(f"Upload attempt {attempt + 1}/{max_retries} failed: {type(e).__name__}: {redact_secrets(e)}. "
                           f"Retrying in {wait}s.")
            time.sleep(wait)
    logger.error("All upload attempts failed. Local artifact preserved. Manual upload required.")
    raise RuntimeError("Persistent upload failure. Aborting to preserve state.")


class Store:
    """Mirror of the run directory: local copy under WORK_ROOT, persistent copy on the HF Hub."""

    def __init__(self, api: HfApi, repo_id: str, run_dir: str, work_root: str):
        self.api, self.repo_id, self.run_dir = api, repo_id, run_dir.strip("/")
        self.local_root = os.path.join(work_root, self.run_dir)

    def local(self, rel: str) -> str:
        path = os.path.join(self.local_root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        return path

    def repo_path(self, rel: str) -> str:
        return f"{self.run_dir}/{rel}"

    def upload(self, rel: str):
        path = os.path.join(self.local_root, rel)
        assert os.path.exists(path), f"Cannot upload missing local file: {path}"
        assert_no_secrets(path)
        upload_with_retry(lambda p=path, r=self.repo_path(rel): self.api.upload_file(
            path_or_fileobj=p, path_in_repo=r, repo_id=self.repo_id, repo_type="dataset"))
        logger.debug(f"Uploaded {rel}")

    def download(self, rel: str, required: bool = False):
        """Download run_dir/rel into the local mirror. Returns the local path or None if absent."""
        from huggingface_hub import hf_hub_download
        last_err = None
        for attempt in range(3):
            try:
                cached = hf_hub_download(repo_id=self.repo_id, filename=self.repo_path(rel),
                                         repo_type="dataset", token=SECRETS["HF_TOKEN"])
                dest = self.local(rel)
                shutil.copyfile(cached, dest)
                return dest
            except EntryNotFoundError:
                if required:
                    raise FileNotFoundError(f"{self.repo_path(rel)} not found in {self.repo_id}")
                return None
            except Exception as e:
                if "404" in str(e) and not required:
                    return None
                last_err = e
                time.sleep(5 * (2 ** attempt))
        raise RuntimeError(f"Download failed for {rel}: {type(last_err).__name__}: {last_err}")

    def write_json(self, rel: str, data: dict, upload: bool = True):
        path = self.local(rel)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f, indent=2, default=str)
        shutil.move(tmp, path)   # atomic rename on POSIX
        if upload:
            self.upload(rel)


def initialize_storage(api: HfApi, repo_id: str, run_dir: str):
    for subdir in SUBDIRS:
        path = os.path.join(run_dir, subdir, ".gitkeep")
        upload_with_retry(lambda p=path: api.upload_file(
            path_or_fileobj=b"", path_in_repo=p, repo_id=repo_id, repo_type="dataset"))
    logger.info(f"Storage initialized at {repo_id}/{run_dir}")


def write_run_metadata(store: Store, status: str, extra: dict = None, base: dict = None):
    meta = dict(base or {})
    meta.update({
        "run_id": RUN_ID if not RESUME_RUN_DIR else store.run_dir.rsplit("_", 1)[-1],
        "experiment_name": EXPERIMENT_NAME,
        "model_name": MODEL_NAME,
        "status": status,
        "completed": status == "completed",
        "environment": ENV,
        "config": CONFIG_SNAPSHOT,
    })
    meta.setdefault("timestamp_start", datetime.now().isoformat())
    meta.setdefault("timestamp_end", None)
    meta.setdefault("latest_checkpoint_step", None)
    if extra:
        meta.update(extra)
    store.write_json("metadata/run_metadata.json", meta)
    return meta


def setup_storage():
    hf_repo_id = f"{SECRETS['HF_USERNAME']}/{EXPERIMENT_NAME}"
    api = HfApi(token=SECRETS["HF_TOKEN"])
    upload_with_retry(lambda: api.create_repo(repo_id=hf_repo_id, repo_type="dataset",
                                              exist_ok=True, private=True))
    logger.info(f"Repository confirmed: {hf_repo_id}")
    if RESUME_RUN_DIR:
        run_dir = RESUME_RUN_DIR.strip("/")
        store = Store(api, hf_repo_id, run_dir, WORK_ROOT)
        meta_path = store.download("metadata/run_metadata.json", required=True)
        with open(meta_path) as f:
            meta = json.load(f)
        meta = write_run_metadata(store, "running", base=meta,
                                  extra={"resumed_at": datetime.now().isoformat()})
        logger.info(f"Resuming run directory {run_dir}")
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = f"{EXPERIMENT_NAME}/{MODEL_NAME}/{timestamp}_{RUN_ID}"
        store = Store(api, hf_repo_id, run_dir, WORK_ROOT)
        initialize_storage(api, hf_repo_id, run_dir)
        meta = write_run_metadata(store, "running")
        logger.info(f"New run directory {run_dir}")
    print(f"RUN_DIR = {run_dir}   (set RESUME_RUN_DIR to this value to resume after an interruption)")
    return api, hf_repo_id, run_dir, store, meta


API, HF_REPO_ID, RUN_DIR, STORE, RUN_META = setup_storage()
