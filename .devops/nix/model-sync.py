"""Reconcile declared IDs through the Gufo CLI without managing extensions.

With clean, a sync in which every model succeeded then deletes what no declared
model needs, undeclared installed models included."""
import json
import subprocess
import sys

# LoRA adapters, installed by their link without an extension.
LINKS = ("https://huggingface.co/", "https://hf.co/")


def sync(binary, models, clean=False):
    listing = json.loads(subprocess.check_output(
        [binary, "model", "list", "--json"], text=True))
    # An adapter's ID may be the one of a model an extension offers.
    rows = {row["id"]: row for row in listing["models"]
            if not (row.get("source") or "").startswith(LINKS)}
    sources = {row.get("source") for row in listing["models"]}
    errors = []
    for model in models:
        row = rows.get(model)
        if not model.startswith(("loom-fun/", *LINKS)):
            if row is None:
                errors.append(f"{model}: not in gufo model list")
            elif row.get("extensionStatus") not in ("built-in", "installed"):
                errors.append(f"{model}: requires extension {row['extension']}; "
                              f"run gufo extension install {row['extension']} as the sync user")
            elif not row.get("downloadable", False):
                errors.append(f"{model}: extension {row['extension']} has no pinned download metadata")
    if errors:
        raise RuntimeError("\n".join(errors))
    failed = False
    for model in models:
        if model.startswith(LINKS):
            # Another spelling of an installed link only installs it again.
            command = "update" if model in sources else "install"
        elif not model.startswith("loom-fun/"):
            row = rows[model]
            command = "update" if "path" in row else "install"
        else:
            command = "install"
        result = subprocess.run([binary, "model", command, model], check=False)
        failed = result.returncode != 0 or failed

    # A run with a failure deletes nothing: the store may be mid-change.
    if clean and not failed:
        keep = [argument for model in models for argument in ("--keep", model)]
        failed = subprocess.run([binary, "model", "clean", "--delete", *keep], check=False).returncode != 0
    return int(failed)


if __name__ == "__main__":
    try:
        sys.exit(sync(sys.argv[1], json.loads(sys.argv[2]), sys.argv[3:] == ["clean"]))
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        print(f"gufo model sync: {error}", file=sys.stderr)
        sys.exit(1)
