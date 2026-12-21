"""Build the four-channel pressure panel from the two original Zenodo archives."""

import argparse
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat

DATA = Path(__file__).resolve().parent / "data"
TO_PA = 249.08891


def metadata(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def check_array(key, values, hashes, shape):
    if values.shape != shape or values.dtype != np.dtype("<f4"):
        raise ValueError(f"Unexpected shape or dtype for {key}: {values.shape}, {values.dtype}")
    digest = hashlib.sha256(values.tobytes(order="C")).hexdigest()
    if digest != hashes[key]:
        raise ValueError(f"{key} differs from the study. Check the release, taps and units.")


def verify(path, manifest):
    """Verify content independently of ZIP layout and zlib version."""
    hashes = metadata("arrays.json")
    shapes = {f"{key}_edges": (4, 4, 5) for key in ("source", "target")}
    for row in manifest["trials"]:
        shapes[row["id"]] = (4, 15000 if row["split"] == "source" else 30000)
    with np.load(path, allow_pickle=False) as archive:
        if sorted(archive.files) != sorted(shapes) or set(hashes) != set(shapes):
            raise ValueError("Expected exactly 49 pressure records and two geometry arrays.")
        for key, shape in shapes.items():
            check_array(key, archive[key], hashes, shape)
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def records(root, ids):
    """Read only selected members, without extracting either full volume."""
    wanted = {key + "_01.mat" for key in ids}
    matches = {}
    archive = None if root.is_dir() else ZipFile(root)
    try:
        candidates = root.rglob("*.mat") if archive is None else archive.namelist()
        for entry in candidates:
            p = Path(entry)
            if "__MACOSX" in p.parts or p.name not in wanted:
                continue
            if p.name in matches:
                raise ValueError(f"Duplicate record {p.name} in {root}")
            matches[p.name] = entry
        missing = wanted.difference(matches)
        if missing:
            raise FileNotFoundError(f"Missing in {root}: {', '.join(sorted(missing))}")

        def open_record(key):
            member = matches[key + "_01.mat"]
            return member.open("rb") if archive is None else archive.open(member)

        yield open_record
    finally:
        if archive is not None:
            archive.close()


def pressure(handle, taps, length, fs):
    data = loadmat(handle, simplify_cells=True)["sDATA"]
    record = data["sRECORD"]
    if record["nSampleRate_Hz"] != fs:
        raise ValueError(f"Expected {fs} Hz")
    names = [channel["cID"] for channel in data["sCHANNEL"]]
    if any(names.count(name) != 1 for name in taps):
        raise ValueError(f"Expected each sensor exactly once: {taps}")
    samples = record["nDataSamples"]
    columns = [names.index(name) for name in taps]
    return np.ascontiguousarray(samples[:length, columns].T * TO_PA, dtype="<f4")


def build(source, target, manifest):
    hashes = metadata("arrays.json")
    arrays = {k: np.array(v, dtype="<f4") for k, v in metadata("geometry.json").items()}
    for role, path, length in [("source", source, 15000), ("target", target, 30000)]:
        taps = [tap[role] for tap in manifest["taps"]]
        ids = [
            r["id"] for r in manifest["trials"] if (r["split"] == "source") == (role == "source")
        ]
        with records(path, ids) as open_record:
            for key in ids:
                with open_record(key) as handle:
                    values = pressure(handle, taps, length, manifest["fs"])
                check_array(key, values, hashes, (4, length))
                arrays[key] = values
                print(f"Verified {key}", flush=True)
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="ProMoTWA Vol. 1 ZIP or directory")
    parser.add_argument("--target", type=Path, help="TFCA Vol. 2 ZIP or directory")
    parser.add_argument("--check-only", action="store_true", help="Validate the local panel")
    args = parser.parse_args()
    manifest = metadata("manifest.json")
    dest = DATA / "wind.npz"
    if args.check_only:
        digest = verify(dest, manifest)
    else:
        if not (args.source and args.target):
            parser.error("Provide --source and --target, or use --check-only.")
        arrays = build(args.source, args.target, manifest)
        with NamedTemporaryFile(dir=DATA, suffix=".npz", delete=False) as f:
            tmp = Path(f.name)
        try:
            np.savez_compressed(tmp, **arrays)
            digest = verify(tmp, manifest)
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)
    print(f"All 51 arrays match. Archive SHA-256 {digest}")


if __name__ == "__main__":
    main()
