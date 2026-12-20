"""Fetch the training data and the therapy-style evaluation sets.

  python scripts/download_data.py              # everything
  python scripts/download_data.py goemotions   # only the training data
  python scripts/download_data.py domain       # only the evaluation sets

GoEmotions (Apache-2.0) is used for training. The domain sets are used only for evaluation:
EmpatheticDialogues and ESConv are CC BY-NC 4.0 (non-commercial use only); AnnoMI is described
as public domain in its paper. The files are not committed to this repository.
"""
import sys
import tarfile
from pathlib import Path
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data"
DOMAIN = OUT / "domain"

GOEMOTIONS = "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/"
ED_TAR = "https://dl.fbaipublicfiles.com/parlai/empatheticdialogues/empatheticdialogues.tar.gz"
ESCONV = "https://raw.githubusercontent.com/thu-coai/Emotional-Support-Conversation/main/ESConv.json"
ANNOMI = "https://raw.githubusercontent.com/uccollab/AnnoMI/main/AnnoMI-simple.csv"


def fetch(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    urlretrieve(url, dest)
    print("saved", dest.relative_to(ROOT))


def goemotions() -> None:
    for name in ["train.tsv", "dev.tsv", "test.tsv", "emotions.txt", "ekman_mapping.json"]:
        fetch(GOEMOTIONS + name, OUT / name)


def domain() -> None:
    tar = DOMAIN / "empatheticdialogues.tar.gz"
    fetch(ED_TAR, tar)
    with tarfile.open(tar) as t:
        t.extractall(DOMAIN, filter="data")
    tar.unlink()
    print("extracted", (DOMAIN / "empatheticdialogues").relative_to(ROOT))
    fetch(ESCONV, DOMAIN / "ESConv.json")
    fetch(ANNOMI, DOMAIN / "AnnoMI-simple.csv")


if __name__ == "__main__":
    which = sys.argv[1:] or ["goemotions", "domain"]
    for w in which:
        {"goemotions": goemotions, "domain": domain}[w]()
