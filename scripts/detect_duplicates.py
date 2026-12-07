"""Group exact files and candidate visual matches across all sources and splits."""
from collections import defaultdict
from hashlib import file_digest

from PIL import Image


def signatures(path, image=None):
    with path.open("rb") as stream:
        exact = file_digest(stream, "sha256").hexdigest()
    if image is None:
        return exact, None
    return exact, signatures_from_pixels(image)

def mirrored_hash(image):
    return signatures_from_pixels(image.transpose(Image.Transpose.FLIP_LEFT_RIGHT))


def signatures_from_pixels(image):
    values = list(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS).getdata())
    bits = [values[index] > values[index + 1] for index in range(72) if index % 9 != 8]
    return sum(int(bit) << index for index, bit in enumerate(reversed(bits)))


def duplicate_groups(records, threshold=5):
    parents = list(range(len(records)))
    edge_types = defaultdict(set)

    def root(member):
        while member != parents[member]:
            parents[member] = parents[parents[member]]
            member = parents[member]
        return member

    def link(left, right, match):
        left_root, right_root = root(left), root(right)
        if left_root != right_root:
            parents[right_root] = left_root
            edge_types[left_root].update(edge_types.pop(right_root, ()))
        edge_types[left_root].add(match)

    exact = {}
    buckets = defaultdict(list)
    width, remainder = divmod(64, threshold + 1)
    for index, record in enumerate(records):
        if record["sha256"] in exact:
            link(exact[record["sha256"]], index, "exact")
        exact.setdefault(record["sha256"], index)
        if record["dhash"] is None:
            continue
        checked = set()
        for value in {record["dhash"], record["mirror"]}:
            offset = 0
            for band in range(threshold + 1):
                size = width + (band < remainder)
                token = (band, (value >> offset) & ((1 << size) - 1))
                offset += size
                for previous in buckets[token]:
                    if previous in checked or previous == index:
                        continue
                    checked.add(previous)
                    other = records[previous]
                    if other["sha256"] == record["sha256"]:
                        continue
                    distance = min((a ^ b).bit_count() for a in (record["dhash"], record["mirror"])
                                   for b in (other["dhash"], other["mirror"]))
                    if distance <= threshold:
                        link(previous, index, "near")
                buckets[token].append(index)
    groups = defaultdict(list)
    for index, record in enumerate(records):
        groups[root(index)].append(record)
    for number, (leader, members) in enumerate(groups.items(), 1):
        if len(members) < 2:
            continue
        cross_split = len({member["split"] for member in members}) > 1
        cross_source = len({member["dataset"] for member in members}) > 1
        for member in members:
            yield dict(group_id=number, match_types="+".join(sorted(edge_types[leader])),
                       cross_source=cross_source, cross_split=cross_split,
                       dataset=member["dataset"], split=member["split"],
                       image=member["image"], sha256=member["sha256"])
