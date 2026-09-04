#!/usr/bin/env python
"""Materialise ColPali's weights as a stable, hub-free directory.

`vidore/colpali-v1.3` is **not** a full model -- it is a 109 MB LoRA adapter
whose `adapter_config.json` names `vidore/colpaligemma-3b-pt-448-base` (5.8 GB)
as its base. Loading the adapter alone therefore still reaches for the base by
repo id, which is the remaining HF-cache dependency even when the adapter sits
on local disk.

This script writes both halves into one directory the service can be pointed at:

    <out>/adapter/    adapter_config.json, adapter_model.safetensors, processor files
    <out>/base/       config.json, model-0000*-of-0000*.safetensors, index

Files are **hardlinked** from the HF cache by default, so the export costs no
additional disk -- the cache and the export are the same bytes. Pass `--copy` to
take real copies (needed if the export must survive `huggingface-cli delete-cache`
or live on another filesystem).

The HF cache layout this reads (`hub/models--<org>--<name>/snapshots/<sha>/`) is
stable but private API. If a future huggingface_hub changes it, this script is
the only thing that breaks -- the service only ever sees the exported directory.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ADAPTER_REPO = "vidore/colpali-v1.3"
BASE_REPO = "vidore/colpaligemma-3b-pt-448-base"

# Everything the processor and the model loader need, per half. Listed rather
# than globbed so a missing file is an error here instead of a confusing
# failure inside from_pretrained.
ADAPTER_FILES = [
    "adapter_config.json",
    "adapter_model.safetensors",
    "preprocessor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
]
BASE_REQUIRED = ["config.json"]


def default_cache() -> Path:
    """Where huggingface_hub keeps its hub cache, honouring the usual overrides."""
    if hub := os.environ.get("HUGGINGFACE_HUB_CACHE"):
        return Path(hub)
    home = os.environ.get("HF_HOME")
    return Path(home) / "hub" if home else Path.home() / ".cache" / "huggingface" / "hub"


def snapshot_dir(cache: Path, repo: str, revision: str | None = None) -> Path:
    """Resolve a repo to its snapshot directory, following `refs/main` by default."""
    repo_dir = cache / ("models--" + repo.replace("/", "--"))
    if not repo_dir.is_dir():
        raise SystemExit(
            f"{repo} is not in the cache at {cache}.\nDownload it first:  hf download {repo}"
        )
    if revision is None:
        ref = repo_dir / "refs" / "main"
        if not ref.is_file():
            raise SystemExit(f"{repo_dir} has no refs/main; pass --revision explicitly")
        revision = ref.read_text().strip()

    snapshot = repo_dir / "snapshots" / revision
    if not snapshot.is_dir():
        available = [p.name for p in (repo_dir / "snapshots").iterdir()]
        raise SystemExit(f"revision {revision} not cached for {repo}; have: {available}")
    return snapshot


def place(source: Path, target: Path, copy: bool) -> tuple[int, str]:
    """Put one cache file in the export. Returns (size, "link" or "copy").

    Only `*.safetensors` are hardlinked. Everything else -- the configs, the
    tokenizer -- is copied even in link mode, and deliberately so: a hardlink
    shares an inode with the HF cache blob, so editing an exported config in
    place would silently rewrite the cache for every other project on this
    machine. (Learned the hard way.) The text files total ~35 MB; the 5.9 GB of
    weights, which nobody hand-edits, keep the hardlink.
    """
    real = source.resolve()  # the cache stores snapshots as symlinks to blobs
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        target.unlink()

    linkable = not copy and source.suffix == ".safetensors"
    if linkable:
        try:
            os.link(real, target)
            return target.stat().st_size, "link"
        except OSError:
            print(f"    (cross-device; copying {target.name})")
    shutil.copy2(real, target)
    return target.stat().st_size, "copy"


def export_half(snapshot: Path, out: Path, files: list[str], copy: bool) -> int:
    """Place `files` from a snapshot into `out`. Returns total bytes placed."""
    total = 0
    for name in files:
        source = snapshot / name
        if not source.exists():
            raise SystemExit(f"{snapshot} is missing {name}")
        size, how = place(source, out / name, copy)
        total += size
        print(f"    {name:40} {size / 1e6:>9.1f} MB  {how}")
    return total


def base_files(snapshot: Path) -> list[str]:
    """The base's config plus whatever weight shards this revision actually has."""
    weights = sorted(p.name for p in snapshot.glob("*.safetensors"))
    if not weights:
        raise SystemExit(f"no .safetensors in {snapshot}; is the base download complete?")
    index = [p.name for p in snapshot.glob("*.safetensors.index.json")]
    return BASE_REQUIRED + index + weights


def main() -> int:
    """Export both halves and print the two paths to configure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "models" / "colpali-v1.3",
        help="destination directory (default: <repo>/models/colpali-v1.3)",
    )
    parser.add_argument("--cache", type=Path, default=None, help="HF hub cache to read from")
    parser.add_argument("--adapter-revision", default=None, help="pin the adapter commit sha")
    parser.add_argument("--base-revision", default=None, help="pin the base commit sha")
    parser.add_argument(
        "--copy",
        action="store_true",
        help="take real copies instead of hardlinks (costs ~5.9 GB, survives cache deletion)",
    )
    args = parser.parse_args()

    cache = args.cache or default_cache()
    print(f"cache  {cache}")
    print(f"out    {args.out}")
    print(
        f"mode   {'copy everything' if args.copy else 'hardlink weights, copy configs'}"
        f"{'' if args.copy else '  (weights cost no extra disk)'}\n"
    )

    adapter_snapshot = snapshot_dir(cache, ADAPTER_REPO, args.adapter_revision)
    base_snapshot = snapshot_dir(cache, BASE_REPO, args.base_revision)

    print(f"adapter  {ADAPTER_REPO}")
    print(f"         {adapter_snapshot}")
    adapter_bytes = export_half(adapter_snapshot, args.out / "adapter", ADAPTER_FILES, args.copy)

    print(f"\nbase     {BASE_REPO}")
    print(f"         {base_snapshot}")
    base_bytes = export_half(base_snapshot, args.out / "base", base_files(base_snapshot), args.copy)

    # adapter_config.json is left byte-identical to the cache. Its
    # `base_model_name_or_path` is a repo id and would send a loader back to the
    # hub -- but the service never reads it: it is handed the base directly via
    # DOCRAG_COLPALI_BASE_MODEL. Rewriting the field was tempting and wrong,
    # because the correct value differs between the host and the container, and
    # peft warns about unknown keys if you annotate it instead.
    config = json.loads((args.out / "adapter" / "adapter_config.json").read_text())
    (args.out / "README.md").write_text(
        "# ColPali v1.3, exported for the docrag colpali service\n\n"
        f"Exported from the HF cache by `scripts/export_colpali_weights.py`.\n\n"
        f"- `adapter/` -- {ADAPTER_REPO} ({adapter_bytes / 1e6:.0f} MB LoRA + processor files)\n"
        f"- `base/`    -- {BASE_REPO} ({base_bytes / 1e9:.2f} GB)\n\n"
        "Point the service at both:\n\n"
        "```\n"
        "DOCRAG_COLPALI_ADAPTER=/models/colpali-v1.3/adapter\n"
        "DOCRAG_COLPALI_BASE_MODEL=/models/colpali-v1.3/base\n"
        "```\n\n"
        "`adapter/adapter_config.json` still names the base as a repo id "
        f"(`{config['base_model_name_or_path']}`). That field is unused: the "
        "service loads the base by path and merges the adapter into it, so "
        "nothing here consults the hub or the HF cache.\n"
    )

    total = (adapter_bytes + base_bytes) / 1e9
    print(f"\nexported {total:.2f} GB")
    print(f"base_model_name_or_path in the adapter config: {config['base_model_name_or_path']!r}")
    print("  (informational only -- the service is given the base path explicitly)")

    print("\nConfigure the service with these paths (leaf dirs, not the parent):\n")
    print("  # host / notebooks")
    print(f"  DOCRAG_COLPALI_ADAPTER={args.out / 'adapter'}")
    print(f"  DOCRAG_COLPALI_BASE_MODEL={args.out / 'base'}")
    print("\n  # inside the container (docker/compose.yaml mounts ./models at /models)")
    print("  DOCRAG_COLPALI_ADAPTER=/models/colpali-v1.3/adapter")
    print("  DOCRAG_COLPALI_BASE_MODEL=/models/colpali-v1.3/base")
    return 0


if __name__ == "__main__":
    sys.exit(main())
