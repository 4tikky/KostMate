"""Parse YOLO bounding-box rows and return valid boxes and structural errors."""
import math


def validate(path, classes):
    if not path.is_file():
        return [], [(None, "missing_label")]
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError):
        return [], [(None, "unreadable_label")]
    if not any(line.strip() for line in lines):
        return [], [(None, "empty_label")]
    boxes, issues, seen = [], [], set()
    for number, line in enumerate(lines, 1):
        fields = line.split()
        if not fields:
            continue
        try:
            if len(fields) != 5:
                raise ValueError
            class_id = int(fields[0])
            x, y, w, h = map(float, fields[1:])
        except ValueError:
            issues.append((number, "malformed_row"))
            continue
        errors = []
        if class_id not in classes:
            errors.append("invalid_class_id")
        if not all(map(math.isfinite, (x, y, w, h))) or not all(
                0 <= value <= 1 for value in (x, y, w, h)):
            errors.append("invalid_coordinates")
        elif w == 0 or h == 0:
            errors.append("zero_area")
        elif min(x - w / 2, y - h / 2) < -1e-6 or max(x + w / 2, y + h / 2) > 1 + 1e-6:
            errors.append("outside_image")
        box = (class_id, x, y, w, h)
        if box in seen:
            errors.append("duplicate_annotation")
        if errors:
            issues.extend((number, error) for error in errors)
        else:
            boxes.append(box)
            seen.add(box)
    return boxes, issues


def overlapping_classes(boxes, threshold=0.85):
    """Flag high-IoU boxes from different classes for semantic review."""
    bounds = [(c, x - w / 2, y - h / 2, x + w / 2, y + h / 2, w * h)
              for c, x, y, w, h in boxes]
    for index, (c, left, top, right, bottom, area) in enumerate(bounds):
        for other, x1, y1, x2, y2, other_area in bounds[index + 1:]:
            if c != other:
                intersection = max(0, min(right, x2) - max(left, x1)) * max(
                    0, min(bottom, y2) - max(top, y1))
                if intersection / (area + other_area - intersection) >= threshold:
                    return True
    return False
