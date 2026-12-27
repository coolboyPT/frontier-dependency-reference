"""Stable, namespaced seed derivation independent of Python hash randomization."""

import hashlib
import json


def derive_seed(master: int, namespace: str, *parts: str | int) -> int:
    fields = json.dumps([master, namespace, *parts], ensure_ascii=True, separators=(",", ":"))
    encoded = fields.encode("utf-8")
    digest = hashlib.blake2b(encoded, digest_size=8, person=b"frontier-seed-v1").digest()
    return int.from_bytes(digest, "little")
