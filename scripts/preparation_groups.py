"""Construct conservative leakage groups and deterministic image-level selections."""
import csv
import random
import re
from collections import Counter, defaultdict

from scripts.detect_duplicates import duplicate_groups

SPLIT_RATIOS = {"train": .70, "val": .15, "test": .15}


def lineage(row, config):
    stem = row["path"].stem
    base = re.sub(r"\.rf\.[a-zA-Z0-9]+$", "", stem)
    base = re.sub(r"_(?:jpg|jpeg|png|webp|bmp|tif|tiff)$", "", base, flags=re.I)
    augmented = re.search(r"(?i)[_-](?:aug(?:mented)?|flip|rotate|rotated|crop|mosaic|blur|brightness)(?:[_-]?\d+)?$", base)
    original = base[:augmented.start()] if augmented else base
    for pattern in config.get("augmentation_patterns", {}).get(row["dataset"], []):
        match = re.search(pattern, row["image"])
        if match:
            original, augmented = match["original"], match
            break
    keys = []
    if base != stem or augmented:
        keys.append(("filename_lineage", original.casefold()))
    known_frame = re.fullmatch(r"(.+?)[_-](?:frame|frm)[_-]?\d+", original, re.I)
    if known_frame:
        keys.append(("capture_session", known_frame[1].casefold()))
    for pattern in config.get("session_patterns", {}).get(row["dataset"], []):
        match = re.search(pattern, row["image"])
        if match:
            keys.append(("capture_session", match["session"].casefold()))
    return keys, bool(augmented)


def assign_groups(rows, config, prior=None):
    by_id = {(row["dataset"], row["image"]): i for i, row in enumerate(rows)}
    parent = list(range(len(rows)))
    reasons = defaultdict(set)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def link(a, b, reason):
        a, b = sorted((root(a), root(b)))
        parent[b] = a
        if a != b:
            reasons[a].update(reasons.pop(b, ()))
        reasons[a].update(reason.split("+"))

    matches = {}
    for i, row in enumerate(rows):
        keys, row["augmented"] = lineage(row, config)
        # Index every stem so an explicitly marked derivative can find its original.
        base = re.sub(r"\.rf\.[a-zA-Z0-9]+$", "", row["path"].stem)
        base = re.sub(r"_(?:jpg|jpeg|png|webp|bmp|tif|tiff)$", "", base, flags=re.I)
        keys.append(("filename_lineage", base.casefold()))
        for kind, key in set(keys):
            token = row["dataset"], kind, key
            if token in matches:
                link(i, matches[token], kind)
            matches.setdefault(token, i)
    leaders = {}
    for match in duplicate_groups(rows, config.get("near_threshold", 5)):
        i = by_id[match["dataset"], match["image"]]
        link(leaders.setdefault(match["group_id"], i), i, match["match_types"])
    prior_matched, prior_groups = 0, {}
    if prior:
        hashes = defaultdict(list)
        for i, row in enumerate(rows):
            hashes[row["dataset"], row["sha256"]].append(i)
        with prior.open(newline="", encoding="utf-8-sig") as stream:
            for match in csv.DictReader(stream):
                i = by_id.get((match["dataset"], match["image"]))
                found = hashes.get((match["dataset"], match.get("sha256")), [])
                if i is None and len(found) == 1:
                    i = found[0]
                if i is not None:
                    prior_matched += 1
                    # A historical group may include a now excluded middle member.
                    link(prior_groups.setdefault(match["group_id"], i), i, "phase1_candidate")
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        group = root(i)
        row["group"] = f"g{group + 1:06d}"
        row["group_reasons"] = "+".join(sorted(reasons[group]))
        groups[row["group"]].append(row)
    return groups, prior_matched


def group_classes(rows):
    groups = defaultdict(set)
    for row in rows:
        groups[row["group"]].update(box[0] for box in row["mapped"])
    return groups


def moderately_balance(rows, cap, seed):
    groups = group_classes(rows)
    counts = Counter(name for values in groups.values() for name in values)
    rng = random.Random(seed)
    order = sorted(groups)
    rng.shuffle(order)
    removed = set()
    for group in order:
        names = groups[group]
        if all(counts[name] > cap for name in names):
            removed.add(group)
            counts.subtract(names)
    return [row for row in rows if row["group"] not in removed]


def assign_splits(rows, seed):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    names = group_classes(rows)
    eval_names = group_classes([row for row in rows if not row["augmented"]])
    totals = Counter(name for terms in names.values() for name in terms)
    eval_totals = Counter(name for terms in eval_names.values() for name in terms)
    split_sizes, split_classes = Counter(), defaultdict(Counter)
    rng = random.Random(seed)
    order = sorted(groups)
    rng.shuffle(order)
    # Allocate rare-class groups early, then allocate larger groups first.
    order.sort(key=lambda g: (min(totals[name] for name in names[g]), -len(groups[g])))
    assignments = {}
    for g in order:
        n = len(groups[g])
        independent = sum(not row["augmented"] for row in groups[g])
        choices = list(SPLIT_RATIOS) if independent else ["train"]

        def score(split):
            ratio = SPLIT_RATIOS[split]
            emitted = n if split == "train" else independent
            terms = names[g] if split == "train" else eval_names[g]
            target_size = max(1, ratio * len(rows))
            volume = (split_sizes[split] + emitted / 2) / target_size
            pressure = sum((split_classes[split][name] + .5) / max(1, ratio * totals[name])
                           for name in terms) / max(1, len(terms))
            # Give a class with at least three eligible groups a chance in every split.
            coverage = sum(split_classes[split][name] == 0 and eval_totals[name] >= 3
                           for name in terms) / max(1, len(terms))
            return volume + pressure - coverage

        split = min(choices, key=score)
        assignments[g] = split
        split_sizes[split] += n if split == "train" else independent
        split_classes[split].update(names[g] if split == "train" else eval_names[g])
    return assignments
