"""Shared LIBERO-Occ helpers from the occ_factorial_train_audit experiments."""

import hashlib

import json


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and read(path) != record:
        raise RuntimeError(f"A different protocol is already registered in {path}")
    scratch = path.with_suffix(".part")
    scratch.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    scratch.replace(path)
