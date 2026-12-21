"""Optional rebuild from the original local research directories. Not used by run.py."""

from pathlib import Path
import sys, json, csv, hashlib
import numpy as np

root = Path(sys.argv[1]).resolve()
pilot = root / "promotwa_tfca_transfer_pilot_20261118"
fm = root / "promotwa_downburst_20261114/experiment/fm_onset"
sys.path.insert(0, str(pilot))
import transfer as tr

out = Path(__file__).resolve().parent / "data"
out.mkdir(exist_ok=True)
panel = json.loads((pilot / "panel.json").read_text())
mapping = panel["tap_map"][:4]
meta = dict(
    fs=500,
    unit="Pa",
    taps=mapping,
    source_doi="10.5281/zenodo.18432393",
    target_doi="10.5281/zenodo.18702612",
    trials=[],
)
raw = fm / "output/spatial_joint_forecast"
info = json.loads((raw / "sensor_array.json").read_text())
edges, _ = tr.source_geometry(info["names"], info["geometry"], "twelve_relative_position", 17)
target = tr.target_panel(metadata_only=True)
arrays = dict(source_edges=edges[:4, :4].numpy(), target_edges=target.edges[:4, :4].numpy())


def add(key, values, split, angle, members):
    assert values.shape == (4, 15000 if split == "source" else 30000)
    assert np.isfinite(values).all()
    arrays[key] = np.ascontiguousarray(values, dtype=np.float32)
    meta["trials"].append(dict(id=key, split=split, angle=angle, file=members))


with (fm / "output/sustained_pressure_classifier/original/labels.csv").open() as f:
    for row in csv.DictReader(f):
        if row["split"] != "train" or row["kind"] != "background":
            continue
        key = row["trial"]
        file = raw / "abl_roof" / (key.replace("#", "_") + ".npz")
        with np.load(file) as a:
            assert a["tap_names"][:4].tolist() == [r["source"] for r in mapping]
            add(key, a["pressure"][:, :4].T * 249.08891, "source", None, file.name)
for key, row in zip(target.trials, panel["panel"]):
    with np.load(pilot / "tfca" / (key + ".npz")) as a:
        assert int(a["fs"]) == 500 and a["taps"][:4].tolist() == [r["target"] for r in mapping]
        add(key, a["pressure_pa"][:, :4].T, row["split"], row["angle"], row["member"][0])
assert len(meta["trials"]) == 49
path = out / "wind.npz"
np.savez_compressed(path, **arrays)
meta["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
(out / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
print(len(meta["trials"]), path.stat().st_size, meta["sha256"])
