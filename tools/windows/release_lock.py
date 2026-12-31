#!/usr/bin/env python3
"""Leave the extensions Windows does not support out of a release checkout's lock.

The Windows release ZIP builds extensions.lock, and the configure stops on a
locked extension that is unavailable on the platform. The lock lists what every
platform ships together, so the Windows build drops the others from its own
checkout first.
"""
import argparse
import json
from pathlib import Path


def windows_lock(root):
    """Return the lock Windows builds and the names it leaves out."""
    lock = json.loads((root / "extensions.lock").read_text())
    manifests = {}
    for pattern in ("src/models/*/extension.json", "src/families/*/*/extension.json"):
        for path in root.glob(pattern):
            manifest = json.loads(path.read_text())
            manifests[manifest["name"]] = manifest
    # An unknown name stays: the configure reports it.
    dropped = [name for name in lock["extensions"]
               if name in manifests and "windows" not in manifests[name]["platforms"]]
    kept = [name for name in lock["extensions"] if name not in dropped]
    for name in kept:
        missing = sorted(set(manifests.get(name, {}).get("depends", [])) & set(dropped))
        if missing:
            raise ValueError(f"{name} supports Windows but depends on {', '.join(missing)}, which does not")
    return {**lock, "extensions": kept}, dropped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    path = args.root / "extensions.lock"
    if not path.exists():
        print("No extensions.lock: this release predates it")
        return
    try:
        lock, dropped = windows_lock(args.root)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Windows release lock: {error}\n")
    if dropped:
        path.write_text(json.dumps(lock, indent=2) + "\n")
    print(f"Windows release: {len(lock['extensions'])} extensions; left out: {', '.join(dropped) or 'none'}")


if __name__ == "__main__":
    main()
