"""Build the agent's workspace: a fresh copy of SessionLens holding only data it is allowed to see.

  workspace/
    sessionlens/ scripts/ tests/ results/ requirements.txt README.md   <- code, copied
    data/                                                             <- mounted read-only
      train.tsv                 all 43,410 training comments
      dev_a.tsv                 dev half A: the agent tunes and compares on this
      emotions.txt  ekman_mapping.json
      embeddings/bge-small_train.npy  embeddings/bge-small_dev_a.npy   rows match the tsv files

Never copied: test.tsv, dev half B, dev.tsv (it contains B), the trained model (its thresholds
were tuned on dev), the therapy-domain eval sets, git history, and this agent's own code.

Dev half A/B is the same split scripts/iterate.py used: rng(0) permutation, first half = A.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
COPY = ["sessionlens", "scripts", "tests", "results", "requirements.txt", "README.md"]
# The harness's own tests: they import agent/, which is never copied into the sandbox.
HARNESS_TESTS = ("test_agent.py", "test_sandbox.py", "test_team.py", "test_research.py",
                 "test_reward.py", "test_team_comm.py")
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store", *HARNESS_TESTS)
EMBEDDER = "bge-small"


def dev_halves(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Row indices of dev half A and half B, exactly as in scripts/iterate.py."""
    idx = np.random.default_rng(0).permutation(n)
    return np.sort(idx[: n // 2]), np.sort(idx[n // 2:])


def stage_workspace(dest: str | Path, repo: Path = REPO) -> Path:
    dest = Path(dest)
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f"{dest} is not empty")
    dest.mkdir(parents=True, exist_ok=True)
    for name in COPY:
        src = repo / name
        if src.is_dir():
            shutil.copytree(src, dest / name, ignore=SKIP)
        elif src.is_file():
            shutil.copy2(src, dest / name)

    src_data, data = repo / "data", dest / "data"
    (data / "embeddings").mkdir(parents=True)
    shutil.copy2(src_data / "train.tsv", data / "train.tsv")
    for f in ("emotions.txt", "ekman_mapping.json"):
        shutil.copy2(src_data / f, data / f)

    dev_lines = (src_data / "dev.tsv").read_text().splitlines(keepends=True)
    a, _ = dev_halves(len(dev_lines))
    (data / "dev_a.tsv").write_text("".join(dev_lines[i] for i in a))

    emb = src_data / "cache" / "embeddings"
    shutil.copy2(emb / f"{EMBEDDER}_train.npy", data / "embeddings" / f"{EMBEDDER}_train.npy")
    dev_emb = np.load(emb / f"{EMBEDDER}_dev.npy")
    if len(dev_emb) != len(dev_lines):
        raise ValueError("dev embeddings do not line up with dev.tsv")
    np.save(data / "embeddings" / f"{EMBEDDER}_dev_a.npy", dev_emb[a])

    (dest / "WORKSPACE.json").write_text(json.dumps({
        "data": {"train": "data/train.tsv", "dev_a": "data/dev_a.tsv",
                 "embeddings": f"data/embeddings/{EMBEDDER}_{{train,dev_a}}.npy"},
        "note": "data/ is read-only. There is no test set or dev half B here: final scoring "
                "happens outside this sandbox."}, indent=2))
    return dest
