import json
import random
from pathlib import Path
import logging
import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]     # kate-cd/  (this file is src/common/utils.py)


def seed_everything(seed, deterministic=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def ensure_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def output_dir(group, *sub):
    """outputs/<group>/<sub...>, created if missing. group is 'baselines' or 'foundation'."""
    return ensure_dir(PROJECT_ROOT / "outputs" / group / Path(*sub))


def ckpt_path(group, model_name, tag):
    """Unique checkpoint path, so runs never overwrite each other: <model>_<tag>.pt"""
    return output_dir(group, "checkpoints") / f"{model_name}_{tag}.pt"


def load_config(name):
    """Read configs/.yaml into a dict."""
    with open(PROJECT_ROOT / "configs" / f"{name}.yaml") as f:
        return yaml.safe_load(f)


def save_json(obj, path):
    ensure_dir(Path(path).parent)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)


@torch.no_grad()
def collect_probs(predict_fn, loader, device):
    """P: predicted, T: Ground Truth"""
    P, T = [], []
    for pre, post, y in loader:
        P.append(predict_fn(pre.to(device), post.to(device)).float().cpu())
        T.append(y.bool())
    return torch.cat(P), torch.cat(T)


def get_logger(name, log_file=None):
    """Logger that prints to the console and, optionally, to a file."""
    logger = logging.getLogger(name)
    if logger.handlers:                      # avoid duplicate handlers when a notebook re-runs the cell
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
    handlers = [logging.StreamHandler()]
    if log_file:
        ensure_dir(Path(log_file).parent)
        handlers.append(logging.FileHandler(log_file))
    for h in handlers:
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger