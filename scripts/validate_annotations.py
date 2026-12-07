"""Validate YOLO boxes and optionally recover boxes from simple polygons."""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Annotation:
    line: int
    box: tuple
    polygon: tuple = ()


def normalized(values):
    return all(math.isfinite(value) and 0 <= value <= 1 for value in values)


def box_issues(x, y, w, h):
    if not normalized((x, y, w, h)):
        return ["invalid_coordinates"]
    if w == 0 or h == 0:
        return ["zero_area"]
    if min(x - w / 2, y - h / 2) < -1e-6 or max(x + w / 2, y + h / 2) > 1 + 1e-6:
        return ["outside_image"]
    return []


def cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def intersects(a, b, c, d):
    # The caller has already checked that the edge bounding boxes overlap.
    def sign(value):
        return (value > 0) - (value < 0)

    return (sign(cross(a, b, c)) * sign(cross(a, b, d)) <= 0
            and sign(cross(c, d, a)) * sign(cross(c, d, b)) <= 0)


def simple_ring(points):
    size = len(points)
    edges = []
    for i, a in enumerate(points):
        b = points[(i + 1) % size]
        previous = points[i - 1]
        if cross(previous, a, b) == 0 and (
                (previous[0] - a[0]) * (b[0] - a[0])
                + (previous[1] - a[1]) * (b[1] - a[1])) > 0:
            return False  # Adjacent edges retrace a segment.
        edges.append((min(a[0], b[0]), max(a[0], b[0]), min(a[1], b[1]), max(a[1], b[1]), i, a, b))

    active = []
    for edge in sorted(edges):
        left, _, bottom, top, i, a, b = edge
        active = [other for other in active if other[1] >= left]
        for _, _, low, high, j, c, d in active:
            adjacent = abs(i - j) in (1, size - 1)
            if not adjacent and low <= top and high >= bottom and intersects(a, b, c, d):
                return False
        active.append(edge)
    return True


def polygon_box(values):
    if not normalized(values):
        return (), (), "invalid_polygon_coordinates"
    points = tuple(zip(values[::2], values[1::2]))
    if points[0] == points[-1]:
        points = points[:-1]
    if len(points) < 3 or len(set(points)) != len(points):
        return (), (), "invalid_polygon_vertices"
    if not simple_ring(points):
        return (), (), "self_intersecting_polygon"
    xs, ys = zip(*points)
    left, right, top, bottom = min(xs), max(xs), min(ys), max(ys)
    width, height = right - left, bottom - top
    area_twice = math.fsum(cross(points[0], points[i], points[i + 1])
                           for i in range(1, len(points) - 1))
    if width <= 0 or height <= 0 or abs(area_twice) <= 1e-12 * width * height:
        return (), (), "degenerate_polygon"
    return (left + width / 2, top + height / 2, width, height), points, None


def inspect_labels(path, classes, *, allow_polygons=False):
    """Return accepted rows, issue codes, and detected polygon-shaped rows."""
    if not path.is_file():
        return [], [(None, "missing_label")], 0
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError):
        return [], [(None, "unreadable_label")], 0
    if not any(line.strip() for line in lines):
        return [], [(None, "empty_label")], 0

    annotations, issues = [], []
    polygons_detected = 0
    for number, line in enumerate(lines, 1):
        fields = line.split()
        if not fields:
            continue
        polygon_shaped = allow_polygons and len(fields) >= 7 and len(fields) % 2 == 1
        polygons_detected += polygon_shaped
        try:
            if len(fields) != 5 and not polygon_shaped:
                raise ValueError
            class_id = int(fields[0])
            coordinates = tuple(map(float, fields[1:]))
        except ValueError:
            issues.append((number, "malformed_polygon" if polygon_shaped else "malformed_row"))
            continue
        errors = [] if class_id in classes else ["invalid_class_id"]
        points = ()
        if polygon_shaped:
            coordinates, points, error = polygon_box(coordinates)
            if error:
                errors.append(error)
        else:
            errors.extend(box_issues(*coordinates))
        if errors:
            issues.extend((number, error) for error in errors)
        else:
            annotations.append(Annotation(number, (class_id, *coordinates), points))
    return annotations, issues, polygons_detected


def validate(path, classes):
    annotations, issues, _ = inspect_labels(path, classes)
    boxes, seen = [], set()
    for row in annotations:
        if row.box in seen:
            issues.append((row.line, "duplicate_annotation"))
        else:
            boxes.append(row.box)
            seen.add(row.box)
    return boxes, sorted(issues, key=lambda issue: issue[0] or 0)


def overlapping_classes(boxes, threshold=0.85):
    """Flag high-IoU boxes from different classes for semantic review."""
    bounds = [(c, x - w / 2, y - h / 2, x + w / 2, y + h / 2, w * h)
              for c, x, y, w, h in boxes]
    for index, (c, left, top, right, bottom, area) in enumerate(bounds):
        for other, x1, y1, x2, y2, other_area in bounds[index + 1:]:
            if c != other:
                intersection = max(0, min(right, x2) - max(left, x1)) * max(
                    0, min(bottom, y2) - max(top, y1))
                union = area + other_area - intersection
                if union > 0 and intersection / union >= threshold:
                    return True
    return False
