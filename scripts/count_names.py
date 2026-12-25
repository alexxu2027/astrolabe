"""Count what read_names.py found: photos with a business, a street sign or a place name. Tune photos, local only."""

import re
from collections import Counter

import numpy as np
from ask_vlm import TUNE, answers, saved

from astrolabe.worth import load

KINDS = ("business", "logo", "street", "place", "other")


def items(text: str) -> dict[str, list[str]]:
    """Kind -> distinct names. Empty lines, "none" and names without two letters in a row are dropped."""
    out: dict[str, list[str]] = {k: [] for k in KINDS}
    for line in text.splitlines():
        kind, _, name = line.partition(":")
        kind, name = kind.strip().lower(), name.strip()
        if kind in out and name.lower() not in ("", "none", "n/a") and re.search(r"[^\W\d_]{2}", name) and name not in out[kind]:
            out[kind].append(name)
    return out


def main() -> None:
    for ds in TUNE:
        d = load(ds)
        country, who = (dict(zip(d["ids"], d[k])) for k in ("country", "photographer"))
        got = {i: items(a) for i, a in saved(answers(ds, "Qwen/Qwen3.5-9B", "names", 1024)).items()}
        for label, ids in (("all", list(got)), ("US only", [i for i in got if country[i] == "US"])):
            if not ids:
                continue
            shops = np.array([len({x.casefold() for x in got[i]["business"] + got[i]["logo"]}) for i in ids])
            has = {k: np.array([bool(got[i][k]) for i in ids]) for k in KINDS}
            use = (shops > 0) | has["street"] | has["place"]
            print(f"{ds} {label}: {len(ids)} photos, {len({who[i] for i in ids})} photographers | any writing "
                  f"{np.mean([any(got[i].values()) for i in ids]):.0%} | 1+ business {np.mean(shops > 0):.0%} | "
                  f"2+ {np.mean(shops > 1):.0%} | street {has['street'].mean():.0%} | "
                  f"place {has['place'].mean():.0%} | any of these {use.mean():.0%} | "
                  f"two or more clues {np.mean(shops + has['street'] + has['place'] > 1):.0%}")
        print("  most common:", Counter(x.casefold() for v in got.values() for x in v["business"] + v["logo"]).most_common(12))


if __name__ == "__main__":
    main()
