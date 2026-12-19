"""Fetch the GoEmotions splits (Apache-2.0) from the google-research GitHub repository."""
from pathlib import Path
from urllib.request import urlretrieve

BASE = "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/"
OUT = Path(__file__).resolve().parent.parent / "data"

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name in ["train.tsv", "dev.tsv", "test.tsv", "emotions.txt", "ekman_mapping.json"]:
        urlretrieve(BASE + name, OUT / name)
        print("saved", OUT / name)
