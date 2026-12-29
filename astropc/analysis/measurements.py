"""Read the Frontiers Supplementary Data Sheet 1 without installing data."""

from contextlib import contextmanager
import csv
from hashlib import sha256
from io import BytesIO, TextIOWrapper
import json
from pathlib import Path, PurePosixPath
import stat
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from reproduction.experiments.records import digest

VERSION = "2.5.2"
ROOT_NAME = "Astro-PC-data"
ZIP_BYTES = 13_596_247
ZIP_SHA256 = "8509b6a23f30075bcb2e46980094a53d3db613386790d01b8c5c9241e848c7d2"
MANIFEST_SHA256 = "ea0eb6a02ad093c1cc37b16c643320cdd72d56c716591af26813c10a0f82172e"
HEADERS = {"manifest.json", "manifest.csv", "README.md"}


def _names(names):
    result = set()
    seen = set()
    for name in names:
        path = PurePosixPath(name)
        if (not name or path.is_absolute() or path.as_posix() != name or ".." in path.parts
                or "\\" in name or ":" in name or any(part.endswith((" ", ".")) for part in path.parts)):
            raise ValueError(f"Unsafe supplement path: {name!r}")
        if name.casefold() in seen:
            raise ValueError(f"Duplicate supplement member: {name}")
        seen.add(name.casefold())
        result.add(name)
    return result


def _csv(raw, name, expected):
    with TextIOWrapper(BytesIO(raw), encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        if not header or not all(header) or len(set(header)) != len(header):
            raise ValueError(f"Invalid columns: {name}")
        count = 0
        for count, fields in enumerate(reader, 1):
            if len(fields) != len(header) or any(t.lower() in {"nan", "inf", "+inf", "-inf"} for t in fields):
                raise ValueError(f"Invalid {name} row {count}")
        if count != expected:
            raise ValueError(f"Row count mismatch: {name}")
    return count


def _schedule(raw, name):
    import numpy as np

    steps = {"short": 96, "full": 938}[name.split("/")[-2]]
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        if sorted(data.files) != ["gains", "removals"]:
            raise ValueError(f"Unexpected replay arrays: {name}")
        gains, events = data["gains"], data["removals"]
        sizes = np.array([784*256, 256*256, 256*256, 256*128, 128*10])
        if (gains.dtype != np.float32 or gains.shape != (steps, 5) or not np.isfinite(gains).all()
                or events.dtype != np.int32 or events.ndim != 2 or events.shape[1] != 3
                or (events < 0).any() or (events[:, 0] < 1).any() or (events[:, 0] > steps).any()
                or (events[:, 1] >= 5).any() or (events[:, 2] >= sizes[events[:, 1]]).any()
                or len(np.unique(events[:, 1:], axis=0)) != len(events)):
            raise ValueError(f"Invalid replay schedule: {name}")


def _verify(names, read, dest):
    if not HEADERS <= names:
        raise ValueError("Expected Supplementary Data Sheet 1 with manifest.json, manifest.csv and README.md")
    raw = read("manifest.json")
    meta = json.loads(raw)
    if (meta.get("format") != "astro-pc-supplement" or meta.get("schema_version") != 1
            or meta.get("edition") != VERSION or meta.get("partial") is not False
            or meta.get("pending") or meta.get("partial_tables") or meta.get("data_index") != "manifest.csv"
            or meta.get("data_files") != 113 or meta.get("csv_data_rows") != 570740):
        raise ValueError("Expected the complete Supplementary Data Sheet 1 for this release (schema 1)")
    if sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Supplement manifest checksum mismatch")
    index = read("manifest.csv")
    if (sha256(index).hexdigest() != meta["manifest_sha256"]
            or sha256(read("README.md")).hexdigest() != meta["readme_sha256"]):
        raise ValueError("Supplement index or guide checksum mismatch")
    rows = list(csv.DictReader(index.decode("utf-8-sig").splitlines()))
    files = _names(r["file"] for r in rows)
    if len(files) != meta["data_files"] or files | HEADERS != names or files & HEADERS:
        raise ValueError(f"Missing or unlisted supplement members: {sorted(names ^ (files | HEADERS))}")
    schedules = {f"mnist/replay/schedules/{budget}/{role}_{s + offset}.npz"
                 for budget in ("short", "full") for role, offset in (("recipient", 0), ("donor", 1000))
                 for s in range(5)}
    if schedules != {f for f in files if f.endswith(".npz")}:
        raise ValueError("Incomplete replay schedules")
    count = 0
    for row in rows:
        name = row["file"]
        raw = read(name)
        if len(raw) != int(row["bytes"]) or sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError(f"Supplement size or checksum mismatch: {name}")
        if name.endswith(".csv"):
            count += _csv(raw, name, int(row["rows"]))
        elif name.endswith(".npz"):
            _schedule(raw, name)
        elif name.endswith(".json"):
            json.loads(raw)
        else:
            raise ValueError(f"Unexpected file type: {name}")
        path = dest / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    if count != meta["csv_data_rows"]:
        raise ValueError("Unexpected supplement CSV row count")
    return meta


@contextmanager
def inputs(source: Path):
    """Snapshot only checked members in a private directory for this analysis."""
    with TemporaryDirectory(prefix="astro-sheet-") as tmp:
        folder = Path(tmp)
        if source.is_file():
            with ZipFile(source) as bundle:
                entries = bundle.infolist()
                prefix = ROOT_NAME + "/"
                if any(not entry.filename.startswith(prefix) or entry.is_dir()
                       or stat.S_ISLNK(entry.external_attr >> 16) for entry in entries):
                    raise ValueError("Invalid ZIP root or member. Expected Astro-PC-data/")
                names = _names(entry.filename[len(prefix):] for entry in entries)
                if len(names) != 116 or source.stat().st_size != ZIP_BYTES or digest(source) != ZIP_SHA256:
                    raise ValueError("Supplement ZIP size or checksum mismatch")
                meta = _verify(names, lambda name: bundle.read(prefix + name), folder)
        else:
            if not source.is_dir() or source.is_symlink():
                raise ValueError("Provide the Frontiers ZIP or the extracted Astro-PC-data directory")
            paths = list(source.rglob("*"))
            if any(p.is_symlink() or not p.resolve().is_relative_to(source.resolve())
                   or not (p.is_dir() or p.is_file()) for p in paths):
                raise ValueError("Unsafe member in the extracted supplement")
            names = _names(p.relative_to(source).as_posix() for p in paths if p.is_file())
            meta = _verify(names, lambda name: (source / name).read_bytes(), folder)
        yield folder, meta
