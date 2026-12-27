"""Prepare canonical MNIST files for both torchvision and the raw IDX runners."""

import gzip
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

from reproduction.experiments.testing.statistics.replicate.replay import MD5


def prepare_mnist(raw: Path) -> None:
    # torchvision loads the processed cache before consulting the verified IDX files.
    processed = raw.parent / "processed"
    if any((processed / name).exists() for name in ("training.pt", "test.pt")):
        raise ValueError(f"Move the processed MNIST cache in {processed} aside to use the canonical IDX files.")
    for name, expected in MD5.items():
        archive = raw / name
        idx = archive.with_suffix("")
        if not archive.is_file():
            from torchvision.datasets import MNIST
            from torchvision.datasets.utils import download_url

            raw.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=raw) as folder:
                # torchvision 0.21 still lists the retired HTTP mirror first.
                mirror = next(url for url in MNIST.mirrors if url.startswith("https://"))
                download_url(mirror + name, folder, filename=name, md5=expected)
                downloaded = Path(folder) / name
                if hashlib.md5(downloaded.read_bytes()).hexdigest() != expected:
                    raise ValueError(f"Unexpected MNIST download digest: {name}")
                downloaded.replace(archive)
        compressed = archive.read_bytes()
        if hashlib.md5(compressed).hexdigest() != expected:
            raise ValueError(f"Invalid MNIST archive: {archive}. Preserve it and restore a canonical copy.")
        decoded = gzip.decompress(compressed)
        if idx.exists():
            if idx.read_bytes() != decoded:
                raise ValueError(f"MNIST IDX differs from its canonical archive: {idx}")
        else:
            with TemporaryDirectory(dir=raw) as folder:
                staged = Path(folder) / idx.name
                staged.write_bytes(decoded)
                staged.replace(idx)
