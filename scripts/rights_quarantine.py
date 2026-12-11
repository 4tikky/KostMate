"""Track external originals whose usage rights remain unverified."""

import json
import re

PINTEREST_QUARANTINE = "pinterest_quarantine.json"


def quarantined_photos(path):
    if not path.exists():
        return {}
    ledger = json.loads(path.read_text(encoding="utf-8"))
    records = {}
    for row in ledger:
        identifier = row["candidate_id"]
        if (not re.fullmatch(r"drive:[0-9a-f]{20}", identifier) or identifier in records
                or not re.fullmatch(r"[0-9a-f]{64}", row["sha256"])
                or row["discovery_platform"] != "Pinterest" or row["usage_rights"] != "unverified"):
            raise ValueError("Invalid Pinterest quarantine ledger entry.")
        records[identifier] = row
    return records


def require_clear_rights(rows, quarantine):
    hashes = {row["sha256"] for row in quarantine.values()}
    for row in rows:
        if row["role"] not in {"diagnostic", "legacy_eval"} and row["sha256"] in hashes:
            raise ValueError(f"Pinterest photo {row['id']} is quarantined for unverified usage rights.")
