"""Construct conservative leakage groups and deterministic image-level selections."""
import csv
import random
import re
from pathlib import PurePosixPath
from collections import Counter, defaultdict

from scripts.detect_duplicates import duplicate_groups

SPLIT_RATIOS = {"train": .70, "val": .15, "test": .15}


def lineage(row, config):
    stem = row["path"].stem
    base = re.sub(r"\.rf\.[a-zA-Z0-9]+$", "", stem)
    roboflow = base != stem
    if roboflow:
        base = re.sub(r"_(?:jpg|jpeg|png|webp|bmp|tif|tiff)$", "", base, flags=re.I)
    suffix = re.search(r"(?i)[_-](?:aug(?:mented)?|flip|rotate|rotated|crop|mosaic|blur|brightness)(?:[_-]?\d+)?$", base)
    original = base[:suffix.start()] if suffix else base
    for pattern in config.get("augmentation_patterns", {}).get(row["dataset"], []):
        match = re.search(pattern, row["image"])
        if match:
            original, suffix = match["original"], match
            break
    path = PurePosixPath(row["image"])
    folder = path.parts[2:-1] if len(path.parts) >= 3 and path.parts[1] == "images" else path.parts[:-1]
    keys = []
    known_frame = re.fullmatch(r"(.+?)[_-](?:frame|frm)[_-]?\d+", original, re.I)
    if known_frame:
        keys.append(("capture_session", (folder, known_frame[1].casefold())))
    if row["dataset"] == "skincare_detection":
        # Recognize explicit video IDs, never an arbitrary common filename prefix.
        video = re.fullmatch(r"((?:.*[_-])?video[_-]?\d+|.+\.(?:mp4|mov|avi|mkv))"
                             r"[_-](?:(?:frame|frm)[_-]?)?\d+", original, re.I)
        if video:
            keys = [("capture_session", (folder, video[1].casefold()))]
    for pattern in config.get("session_patterns", {}).get(row["dataset"], []):
        match = re.search(pattern, row["image"])
        if match:
            keys.append(("capture_session", ("reviewed_rule", match["session"].casefold())))
    manual = config.get("video_assignments", {}).get(row["dataset"], {}).get(row["image"])
    if manual:
        keys.append(("capture_session", ("reviewed_video", manual.casefold())))
    return keys, bool(suffix), (folder, original.casefold()), bool(suffix or roboflow)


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

    matches, filename_buckets = {}, defaultdict(list)
    for i, row in enumerate(rows):
        keys, row["augmented"], family, marked = lineage(row, config)
        filename_buckets[row["dataset"], family].append((i, marked))
        row["lineage_key"] = "/".join((*family[0], family[1]))
        row["lineage_marked"] = marked
        row["session_keys"] = [str(key) for kind, key in keys if kind == "capture_session"]
        for kind, key in set(keys):
            token = row["dataset"], kind, key
            if token in matches:
                link(i, matches[token], kind)
            matches.setdefault(token, i)
    for members in filename_buckets.values():
        marked = any(flag for _, flag in members)
        for i, _ in members:
            rows[i]["unmarked_name_collision"] = len(members) > 1 and not marked
            if marked and len(members) > 1:
                link(members[0][0], i, "filename_lineage")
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
                expected = match.get("sha256")
                if i is not None and expected and rows[i]["sha256"] != expected:
                    i = None
                found = hashes.get((match["dataset"], expected), [])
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


def evaluation_eligible(row):
    return not row["augmented"] and not row.get("train_only", False)


def assign_splits(rows, seed):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    names = group_classes(rows)
    eval_names = group_classes([row for row in rows if evaluation_eligible(row)])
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
        independent = sum(evaluation_eligible(row) for row in groups[g])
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
            # A small preference for documented originals when split needs are comparable.
            original_preference = .15 if split != "train" and any(
                row.get("verified_original") and evaluation_eligible(row) for row in groups[g]) else 0
            return volume + pressure - coverage - original_preference

        split = min(choices, key=score)
        assignments[g] = split
        split_sizes[split] += n if split == "train" else independent
        split_classes[split].update(names[g] if split == "train" else eval_names[g])
    return assignments
