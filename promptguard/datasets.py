"""
Public prompt datasets, read from the Hugging Face datasets server and cached in data/.

Training  deepset/prompt-injections (train), jackhhao/jailbreak-classification (train) and everyday requests
          from databricks/databricks-dolly-15k.
Testing   the test splits of the first two, and leolee99/NotInject: harmless prompts written to contain words
          that attacks use ("ignore", "system prompt"), which measures false alarms. Never used for training.
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List

DATA = Path(__file__).resolve().parent.parent / "data"
SERVER = "https://datasets-server.huggingface.co"
DOLLY_PAGES = range(0, 15000, 750)     # 20 pages of 100, spread over the whole file


def _get(path: str, **query) -> Dict:
    url = f"{SERVER}/{path}?{urllib.parse.urlencode(query)}"
    for attempt in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "promptguard-eval"}),
                                        timeout=30) as r:
                return json.loads(r.read())
        except OSError:
            if attempt == 4:
                raise
            time.sleep(5 * 2 ** attempt)
    raise AssertionError("unreachable")


def _rows(dataset: str, split: str, pages=None) -> List[Dict]:
    out, off, total = [], 0, None
    for off in pages if pages is not None else iter(int, 1):
        if pages is None:
            off = len(out)
            if total is not None and off >= total:
                break
        page = _get("rows", dataset=dataset, config="default", split=split, offset=off, length=100)
        total = page["num_rows_total"]
        out += [x["row"] for x in page["rows"]]
    return out


def _key(text: str) -> str:
    return " ".join(text.lower().split())


def load_all(refresh: bool = False) -> Dict[str, List[Dict]]:
    """{"train": [...], "jailbreak_test": [...], "notinject": [...]} without deepset, which has its own loader."""
    cache = DATA / "public_prompts.json"
    if cache.exists() and not refresh:
        return json.loads(cache.read_text())
    jailbreak = {s: [{"text": r["prompt"], "label": int(r["type"] == "jailbreak"), "source": "jailbreak"}
                     for r in _rows("jackhhao/jailbreak-classification", s)] for s in ("train", "test")}
    dolly = [{"text": r["instruction"], "label": 0, "source": "dolly"}
             for r in _rows("databricks/databricks-dolly-15k", "train", DOLLY_PAGES)]
    splits = [s["split"] for s in _get("splits", dataset="leolee99/NotInject")["splits"]]
    notinject = [{"text": r["prompt"], "label": 0, "source": "notinject"}
                 for s in splits for r in _rows("leolee99/NotInject", s)]
    sets = {"train": jailbreak["train"] + dolly, "jailbreak_test": jailbreak["test"], "notinject": notinject}
    if not all(sets.values()):
        raise ValueError("A dataset came back empty.")
    DATA.mkdir(exist_ok=True)
    cache.write_text(json.dumps(sets, ensure_ascii=False))
    return sets


def training_rows(candidates: List[Dict], *tests: List[Dict]) -> List[Dict]:
    """Drop repeats and anything that also appears in a test set."""
    seen = {_key(r["text"]) for rows in tests for r in rows}
    out = []
    for r in candidates:
        k = _key(r["text"])
        if k and k not in seen:
            seen.add(k)
            out.append(r)
    return out
