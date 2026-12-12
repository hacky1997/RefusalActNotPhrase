# ============================================================================
# Cell 2 — Environment Detection and Secret Loading
# ============================================================================
import importlib.util


def detect_environment():
    if importlib.util.find_spec("google.colab") is not None:
        return "colab"
    elif os.environ.get("KAGGLE_URL_BASE") is not None:
        return "kaggle"
    else:
        raise RuntimeError(
            "Unsupported environment. This notebook must run in Google Colab "
            "or Kaggle. Local and unknown environments are not supported."
        )


def load_secrets(env: str) -> dict:
    """HF_TOKEN must have read access to the gated Llama 3.1 and Mistral repos."""
    secrets = {}
    required_keys = ["HF_TOKEN", "HF_USERNAME"]
    if env == "colab":
        from google.colab import userdata
        for key in required_keys:
            try:
                val = userdata.get(key)
            except Exception as e:  # SecretNotFoundError / NotebookAccessError
                raise ValueError(f"Required secret '{key}' is missing or not shared with this notebook "
                                 f"(Colab Secrets, key icon in left panel): {type(e).__name__}") from None
            if not val:
                raise ValueError(f"Required secret '{key}' is missing. Add it via Colab Secrets.")
            secrets[key] = val
    elif env == "kaggle":
        from kaggle_secrets import UserSecretsClient
        client = UserSecretsClient()
        for key in required_keys:
            try:
                val = client.get_secret(key)
            except Exception as e:
                raise ValueError(f"Required secret '{key}' is missing (Kaggle: Add-ons -> Secrets): "
                                 f"{type(e).__name__}") from None
            if not val:
                raise ValueError(f"Required secret '{key}' is missing. Add it via Kaggle -> Add-ons -> Secrets.")
            secrets[key] = val
    logger.info(f"Secrets loaded: {list(secrets.keys())}")   # keys only, never values
    return secrets


def setup_environment():
    env = detect_environment()
    logger.info(f"Environment detected: {env}")
    secrets = load_secrets(env)
    # Gated model downloads (in this process and in worker subprocesses) read HF_TOKEN
    # from the environment. The value is never logged or written to disk.
    os.environ["HF_TOKEN"] = secrets["HF_TOKEN"]
    os.environ["HUGGING_FACE_HUB_TOKEN"] = secrets["HF_TOKEN"]
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    work_root = "/kaggle/working" if env == "kaggle" else "/content"
    assert os.path.isdir(work_root), f"Expected working directory {work_root} does not exist"
    return env, secrets, work_root


ENV, SECRETS, WORK_ROOT = setup_environment()
