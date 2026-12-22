"""Do the road scores hold up for photographers the models never saw?

PLONK (road) and the OSV-5M baseline were trained on OSV-5M's training photos.
Nearly all our road test photos are by people who also took some of those, so a
model could be recognising a person's camera, car or home region. This groups
the 2,000 road photos by how many training photos their photographer has.

Needs OSV-5M's train.csv (labels only, no photos) in M:/astrolabe or ASTROLABE_BIG.
Writes results/photographers.md.

Usage: uv run python scripts/photographers.py
"""

import duckdb
import numpy as np

from astrolabe.datasets import ROOT
from astrolabe.keep import gain
from astrolabe.trainset import BIG

MODELS = {"plonk": "PLONK (road-trained)", "osv5m_baseline": "OSV-5M baseline", "streetclip": "StreetCLIP", "geoclip": "GeoCLIP"}
GROUPS = ["none", "1 to 999", "1,000 or more"]

BY_GROUP = """
with taken as (
    select creator_username, count(*) as n from read_csv($train, all_varchar = true) group by 1
)
select s.id, s.country, s.creator_username as who,
       case when t.n is null then 'none' when t.n < 1000 then '1 to 999' else '1,000 or more' end as train_photos
from read_csv($sample, all_varchar = true) s left join taken t using (creator_username)
"""
UNSEEN = """
with capped as (
    select country, creator_username, sequence,
           row_number() over (partition by creator_username order by hash(id)) as k
    from read_csv($test, all_varchar = true)
    where creator_username not in (select creator_username from read_csv($train, all_varchar = true)
                                   where creator_username is not null)
      and id in (select id from here)
      and id not in (select id from read_csv($sample, all_varchar = true))
      and id not in (select id from read_csv($sealed, all_varchar = true))
)
select count(*), count(distinct creator_username), count(distinct country) from capped where k <= 5
"""


def main() -> None:
    con = duckdb.connect(config={"threads": 2, "memory_limit": "3GB"})
    paths = {"train": str(BIG / "osv5m_train" / "train.csv"), "sample": str(ROOT / "eval" / "osv5m_sample_2000.csv")}
    photos = con.execute(BY_GROUP, paths).df()
    n = photos["train_photos"].value_counts()
    lines = ["# Road scores by photographer", "",
             "Share of road test photos put in the right country, grouped by how many OSV-5M **training** photos the same "
             "person took. PLONK (road) and the OSV-5M baseline learned from those training photos. We don't know of any "
             "such link for StreetCLIP and GeoCLIP. In brackets: the 95% range, redrawing whole countries and whole photographers.", "",
             "| Model | " + " | ".join(f"{g} ({n[g]:,} photos)" for g in GROUPS) + " |", "|---|---|---|---|"]
    for model, label in MODELS.items():
        pred = con.execute("select id, country_ok = 'True' as ok from read_csv($f, all_varchar = true)",
                           {"f": str(ROOT / "results" / f"{model}_predictions.csv")}).df()
        m = photos.merge(pred, on="id", validate="one_to_one")
        assert len(m) == len(photos), f"{model}: some photos have no prediction"
        cells = []
        for g in GROUPS:
            d = m[m["train_photos"] == g]
            r = gain(np.zeros(len(d)), d["ok"], d["country"], d["who"])
            cells.append(f"{r['gain']:.0%} ({r['low']:.0%} to {r['high']:.0%})")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    here = {f.stem for f in (ROOT / "data" / "osv5m" / "images" / "test").rglob("*.jpg")}
    con.execute("create temp table here (id varchar)")
    con.execute("insert into here select unnest($ids)", {"ids": sorted(here)})
    left = con.execute(UNSEEN, paths | {"test": str(ROOT / "data" / "osv5m" / "test.csv"),
                                        "sealed": str(ROOT / "eval" / "sealed_road.csv")}).fetchall()[0]
    lines += ["", f"{(photos['train_photos'] != 'none').mean():.1%} of the photos are by someone in the training list. The group without "
              "is small and may be harder places too, so the size of the drop is uncertain; that it only hits the two "
              "models trained on OSV-5M points to the photographers.", "",
              f"For a road test with only unseen photographers, the shard we have holds {left[0]} more photos by {left[1]} people in "
              f"{left[2]} countries, at most five per person and not in any set of ours."]
    (ROOT / "results" / "photographers.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
