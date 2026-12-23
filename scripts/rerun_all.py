"""Rerun Phases 1 to 3 in order, on photos with their faces blurred.

Each finished step leaves a marker in data/blurred/rerun/, so a stopped run
picks up where it left off. A failing step stops everything after it, because
later steps read earlier results. Refuses to start while something else (a
game, say) holds the graphics card's memory.

Never touches the sealed test sets.

Usage: uv run python scripts/rerun_all.py            run what is left
       uv run python scripts/rerun_all.py --list     show the steps and what is done
       uv run python scripts/rerun_all.py --compare [--against main]
                                                     old and new scores -> results/blur_rerun.md
"""

import argparse
import json
import os
import subprocess
import sys
import time

from astrolabe.datasets import BLURRED, DATASETS, FACES, OCR, ROOT

DONE = BLURRED / "rerun"
SETS = ["osv5m", "im2gps3k"]
NEED_FREE_MB = 6000


def steps() -> list[tuple[str, list[str]]]:
    out = []
    for ds in SETS:
        priors = ["streetclip", "plonk", "osv5m_baseline", "geoclip"] + (["plonk_yfcc"] if ds == "im2gps3k" else [])
        out += [(f"guess-{ds}-{p}", ["run_prior.py", "--prior", p, "--dataset", ds]) for p in priors]
        out += [(f"score-{ds}", ["score.py", "--dataset", ds])]
    out += [(f"candidates-{ds}", ["build_candidates.py", "--dataset", ds]) for ds in SETS]
    out += [(f"ocr-{ds}", ["run_ocr.py", "--dataset", ds]) for ds in SETS]
    out += [(f"maps-{ds}-{b}", ["score_maps.py", "--dataset", ds, "--base", b, "--workers", "8"])
            for ds in SETS for b in ("uniform", "land")]
    out += [(f"driving-{ds}", ["predict_drive_side.py", "--dataset", ds]) for ds in SETS]
    return out + [("fuse", ["fuse.py"]), ("confidence", ["confidence.py"]), ("site", ["make_site.py"])]


def free_mb() -> int:
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, check=True)
    return int(r.stdout.split()[0])


def ocr_complete(ds: str) -> bool:
    """fuse.py quietly turns text clues off without this file, so check it first."""
    import pandas as pd
    f = OCR / f"{ds}.jsonl"
    if not f.exists():
        return False
    have = {json.loads(line)["id"] for line in f.read_text(encoding="utf-8").splitlines() if line.strip()}
    return set(pd.read_csv(DATASETS[ds].sample, dtype={"id": str})["id"]) <= have


def run() -> None:
    DONE.mkdir(parents=True, exist_ok=True)
    for ds in SETS:
        if not (FACES / f"{ds}.csv").exists():
            raise SystemExit(f"Find the faces first: scripts/find_faces.py --dataset {ds}")
    env = {k: v for k, v in os.environ.items() if k != "ASTROLABE_OPEN_SEALED"} | {"PYTHONUTF8": "1"}
    for name, cmd in steps():
        mark = DONE / f"{name}.done"
        if mark.exists():
            continue
        if name.startswith(("guess", "candidates", "ocr", "driving")) and free_mb() < NEED_FREE_MB:
            raise SystemExit(f"Stopped before {name}: only {free_mb()} MB of graphics memory is free. Run again later.")
        if name == "fuse" and not all(ocr_complete(ds) for ds in SETS):
            raise SystemExit("Stopped before fuse: some photos have not been read for text.")
        t = time.time()
        with (DONE / f"{name}.log").open("w", encoding="utf-8") as log:
            r = subprocess.run([sys.executable, f"scripts/{cmd[0]}", *cmd[1:]], cwd=ROOT, env=env, stdout=log,
                               stderr=subprocess.STDOUT)
        if r.returncode:
            raise SystemExit(f"{name} failed; see {DONE / (name + '.log')}")
        mark.write_text(f"{time.time() - t:.0f} s\n")
        print(f"{name}: {time.time() - t:.0f} s", flush=True)


def compare(ref: str) -> None:
    def old(f: str) -> dict:
        return json.loads(subprocess.run(["git", "show", f"{ref}:results/{f}"], cwd=ROOT, capture_output=True,
                                         check=True).stdout)

    lines = ["# Before and after blurring faces", "",
             f"Before: the results on `{ref}`, from photos as they are. After: the same photos with faces blurred. "
             "PLONK draws at random, so its scores move a little between runs by themselves.", "",
             "| Test set | Model | Right country | | Within 200 km | | Median miss | |",
             "|---|---|---|---|---|---|---|---|", "| | | before | after | before | after | before | after |"]
    for ds in SETS:
        for p in ["geoclip", "streetclip", "plonk", "plonk_yfcc", "osv5m_baseline"]:
            f = f"{p}{DATASETS[ds].tag}_metrics.json"
            if not (ROOT / "results" / f).exists():
                continue
            a, b = old(f), json.loads((ROOT / "results" / f).read_text(encoding="utf-8"))
            if not b.get("faces_blurred"):
                raise SystemExit(f"results/{f} does not come from blurred photos yet")
            row = [f"{m[k]:.1%}" for k in ("country_accuracy", "within_200km") for m in (a, b)]
            lines.append(f"| {ds} | {p} | {' | '.join(row)} | {a['median_km']:,.0f} km | {b['median_km']:,.0f} km |")
    (ROOT / "results" / "blur_rerun.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--against", default="main")
    a = ap.parse_args()
    if a.list:
        for name, cmd in steps():
            print("done" if (DONE / f"{name}.done").exists() else "    ", name, "  ", " ".join(cmd))
    elif a.compare:
        compare(a.against)
    else:
        run()
