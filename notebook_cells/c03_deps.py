# ============================================================================
# Cell 3 — Dependency Installation
# ============================================================================
import importlib.metadata
import subprocess
import sys

assert sys.version_info >= (3, 10), f"Python >= 3.10 required, found {sys.version.split()[0]}"

REQUIRED = {
    "torch": "2.0.0",
    "transformers": "4.51.0",          # >=4.51 for Qwen3-Embedding; OLMo 2 needs >=4.48
    "datasets": "2.14.0",
    "huggingface_hub": "0.20.0",
    "matplotlib": "3.7.0",
    "numpy": "1.24.0",
    "scikit-learn": "1.3.0",
    "accelerate": "0.24.0",
    "pyyaml": "6.0",
    "sentence-transformers": "3.0.0",
    "scipy": "1.10.0",
    "pandas": "2.0.0",
    "pyarrow": "14.0.0",
    "packaging": "23.0",
}
if INFERENCE_BACKEND == "vllm":
    REQUIRED["vllm"] = "0.10.0"         # V1 engine; T4 (sm_75) supported with float16


def _installed_version(pkg):
    try:
        return importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
        return None


def install_dependencies():
    try:
        from packaging import version as _v
    except ImportError:   # needed for version comparison before anything else is installed
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "packaging>=23.0"], check=True)
        from packaging import version as _v
    torch_loaded_before = sys.modules.get("torch").__version__ if "torch" in sys.modules else None
    # vLLM first: it pins a compatible torch. Others are then installed with lower bounds only.
    order = (["vllm"] if "vllm" in REQUIRED else []) + [p for p in REQUIRED if p != "vllm"]
    for pkg in order:
        have = _installed_version(pkg)
        if have is not None and _v.parse(have) >= _v.parse(REQUIRED[pkg]):
            logger.debug(f"{pkg} {have} satisfies >= {REQUIRED[pkg]}")
            continue
        spec = f"{pkg}>={REQUIRED[pkg]}"
        logger.info(f"Installing {spec} (found {have})")
        proc = subprocess.run([sys.executable, "-m", "pip", "install", "-q", spec],
                              capture_output=True, text=True)
        if proc.returncode != 0:
            logger.error(proc.stderr[-3000:])
            raise RuntimeError(f"pip install failed for {spec}")
    # Version enforcement
    for pkg, min_ver in REQUIRED.items():
        installed = _installed_version(pkg)
        assert installed is not None, f"{pkg} is not installed after installation step. Aborting."
        assert _v.parse(installed) >= _v.parse(min_ver), \
            f"{pkg} version {installed} is below required {min_ver}. Aborting."
    # If torch was imported (Cell 1) and pip replaced it, the kernel must be restarted.
    torch_now = _installed_version("torch")
    if torch_loaded_before is not None and torch_now is not None and \
            _v.parse(torch_loaded_before.split("+")[0]) != _v.parse(torch_now.split("+")[0]):
        raise RuntimeError(
            f"torch was upgraded from {torch_loaded_before} to {torch_now} while already imported. "
            "Restart the kernel and run all cells again from Cell 1 (installation will be skipped).")
    logger.info("All dependencies satisfy minimum versions: " +
                ", ".join(f"{p}={_installed_version(p)}" for p in REQUIRED))


def detect_gpu():
    import torch
    if REQUIRE_GPU and not torch.cuda.is_available():
        raise RuntimeError("GPU required but not available. Aborting.")
    elif not torch.cuda.is_available():
        logger.warning("GPU not available. Running on CPU.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_gpu = torch.cuda.device_count()
    logger.info(f"Device: {device}; GPUs visible: {n_gpu}")
    caps = []
    for i in range(n_gpu):
        props = torch.cuda.get_device_properties(i)
        caps.append((props.major, props.minor))
        logger.info(f"GPU {i}: {torch.cuda.get_device_name(i)}, "
                    f"VRAM {props.total_memory / 1e9:.1f}GB, compute capability {props.major}.{props.minor}")
    bf16_ok = bool(n_gpu) and all(c >= (8, 0) for c in caps)
    if n_gpu < TENSOR_PARALLEL_LARGE:
        logger.warning(f"Only {n_gpu} GPU(s) visible; 7-8B models are configured for "
                       f"tensor parallel = {TENSOR_PARALLEL_LARGE}. They will be run with tp={max(n_gpu, 1)} "
                       "and may not fit in memory.")
    return device, n_gpu, bf16_ok


install_dependencies()
import torch  # noqa: E402  (after installation)
set_seed(SEED)   # re-seed now that torch is importable
DEVICE, N_GPU, GPU_BF16_SUPPORTED = detect_gpu()
