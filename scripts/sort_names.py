"""Ask about each kept name what it is written on: a place's own sign, or a product, poster, vehicle or clothing. Local only.

Version 2 of docs/plan_names.md. The answer is saved as a probability for each choice, so the cut-off can be set
afterwards. Answers go to data/blurred/vlm/<set>/ and are never committed. Resumable.

Usage: python scripts/gpu.py --ram 10 -- python scripts/sort_names.py --set names
"""

import argparse
import json
import sys
import time

from ask_vlm import TUNE, answers, codes, end_last_line, saved
from read_twice import MODEL, SETS, SIDE, fill, photos

from astrolabe.names import kept
from astrolabe.trainset import BIG

CHOICES = {
    "A": "the sign of a shop, restaurant, hotel, company or public building that is in this photo",
    "B": "a sign that names this place: a station, town, park, street or sight",
    "C": "a direction sign to somewhere else",
    "D": "a product, bottle, package or machine",
    "E": "a vehicle, clothing or a person's things",
    "F": "an advertisement, poster, sponsor's banner, sticker or graffiti",
    "G": "a screen, map, book, paper or drawing",
    "H": "something else, or it is not a name",
}


def question(name: str) -> str:
    return (f'The words "{name.replace(chr(34), " ")}" can be read in this photo. What are they written on?\n'
            + "\n".join(f"{k}: {v}" for k, v in CHOICES.items()) + "\nAnswer with one letter only.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", nargs="+", default=["names"], choices=[*SETS, *TUNE])
    a = ap.parse_args()
    from astrolabe.vlm import Witness
    w = Witness(MODEL, codes(), max_pixels=SIDE**2, cache_dir=str(BIG / "hf" / "hub"))
    letters = [w.tok.encode(k, add_special_tokens=False) for k in CHOICES]
    assert all(len(x) == 1 for x in letters)
    for name in a.set:
        _, show = photos(name)
        first, second = (saved(answers(name, MODEL, x, SIDE)) for x in ("whole", "pieces"))
        f = answers(name, MODEL, "sort", SIDE)
        end_last_line(f)
        done, t, n = saved(f), time.time(), 0
        with f.open("a", encoding="utf-8") as out:
            for i in second:
                names = [x for _, x in kept(first[i], second[i])]
                if i in done or not names:
                    continue
                im, got = fill(show(i)), {}
                for x in names:
                    with w.torch.inference_mode():
                        logp, _ = w._read(im, question(x))
                    got[x] = dict(zip(CHOICES, logp[0, [k for k, in letters]].exp().tolist()))
                    n += 1
                out.write(json.dumps({"id": i, "answer": got}, ensure_ascii=False) + "\n")
                out.flush()
        print(f"{name}: {n} names, {(time.time() - t) / max(n, 1):.1f} s each", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
