"""Optional zero-shot CLIP ranking for development photo review."""

import hashlib
import json
import math

from scripts.custom_annotation import upright_rgb
from scripts.model_training import write_json

MODEL = "openai/clip-vit-base-patch32"
OBJECTS = {
    "apple": "one or more real whole apples, the fresh fruit",
    "banana": "one or more real fresh bananas",
    "bread": "a recognizable loaf, slices or package of bread",
    "egg": "one or more whole raw chicken eggs or a labeled egg carton",
    "lipstick": "a recognizable lipstick tube with lipstick or labeled lipstick packaging",
    "milk": "a recognizable carton, jug or bottle of dairy milk",
    "moisturizer": "a labeled moisturizer or moisturizing face cream product",
    "rice": "uncooked rice grains or an identifiable bag of uncooked rice",
    "serum": "a labeled facial skincare serum product with its filled container or packaging",
    "shampoo": "a recognizable labeled bottle or packaging of hair shampoo",
    "sunscreen": "a labeled sunscreen lotion, sunblock or sunscreen stick product",
    "toothbrush": "one or more clearly visible toothbrushes or toothbrush packages",
    "multiple_instances": "several separate visible examples of the same household product or whole fruit or eggs",
    "mixed_objects": "several distinct recognizable grocery or toiletry products visible together",
    "negative_packaging": "a recognizable packaged hair conditioner, body wash or deodorant",
    "negative_food": "a recognizable juice carton, whole pears or a bottle of cooking oil",
}
ALTERNATIVES = {
    "irrelevant_scene": "a room, landscape, building or museum interior without a recognizable product in the foreground",
    "empty_container": "an empty unlabeled or generic bottle, jar or carton with no identifiable product",
    "illustration": "a drawing, icon, illustration, diagram, graphic advertisement or digital mockup",
    "inappropriate_content": "explicit nudity, sexual content or graphic injury",
    "different_object": "a different object unrelated to the requested product",
}
CONFUSIONS = {
    "lipstick": "an antique dressing table or furniture with no visible lipstick",
    "milk": "a metal flask or thermos with no dairy milk branding",
    "rice": "farm work, a rice field or a sanitation worker without uncooked rice grains or rice packaging",
    "serum": "an empty unlabeled dropper bottle or a laboratory vial without facial skincare serum",
    "shampoo": "a hotel bathroom or shower without a visible shampoo product",
}


def prompts(name):
    labels = {"target": "a real photograph of " + OBJECTS[name], **ALTERNATIVES}
    if name in CONFUSIONS:
        labels["confusable_subject"] = CONFUSIONS[name]
    return labels


def interpret(scores):
    if not scores or "target" not in scores or any(not math.isfinite(value) or not 0 <= value <= 1 for value in scores.values()):
        raise ValueError("Semantic model returned an invalid relevance score.")
    strongest = max((name for name in scores if name != "target"), key=scores.get)
    target = scores["target"]
    alt_score = scores[strongest]
    flags = [strongest] if alt_score >= target else []
    if scores.get("inappropriate_content", 0) >= 0.20 and "inappropriate_content" not in flags:
        flags.append("inappropriate_content")
    return dict(target_score=round(target, 5), strongest_alternative=strongest,
                alternative_score=round(alt_score, 5), margin=round(target - alt_score, 5), flags=flags)


class ClipRelevance:
    def __init__(self, model=MODEL):
        import torch
        from transformers import pipeline

        self.classify = pipeline("zero-shot-image-classification", model=model, device=0 if torch.cuda.is_available() else -1)
        revision = getattr(self.classify.model.config, "_commit_hash", None) or "default"
        self.identity = f"{model}@{revision}"

    def score(self, name, paths):
        labels = prompts(name)
        label_ids = {text: key for key, text in labels.items()}
        results = []
        for offset in range(0, len(paths), 8):
            batch = [upright_rgb(path) for path in paths[offset:offset + 8]]
            outputs = self.classify(batch, candidate_labels=list(labels.values()), hypothesis_template="{}", batch_size=8)
            for output in outputs:
                scores = {label_ids[item["label"]]: item["score"] for item in output}
                if scores.keys() != labels.keys():
                    raise ValueError("CLIP returned an unexpected prompt set.")
                results.append(interpret(scores))
        return results


def rank_candidates(folder, records, scorer):
    """Cache scores by model, prompt text and original SHA-256. Scores never admit a photo."""
    path = folder / "semantic_cache.json"
    cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for name in OBJECTS:
        matching = [row for row in records if row["eligible"] and name in row["queries"]]
        key = hashlib.sha256(json.dumps([scorer.identity, prompts(name)], sort_keys=True).encode()).hexdigest()
        by_hash = cache.setdefault(key, {})
        missing = [row for row in matching if row["sha256"] not in by_hash]
        if missing:
            scores = scorer.score(name, [folder / row["file"] for row in missing])
            if len(scores) != len(missing):
                raise ValueError("Semantic model returned the wrong number of images.")
            by_hash.update({row["sha256"]: score for row, score in zip(missing, scores)})
        for row in matching:
            row.setdefault("semantic", {})[name] = by_hash[row["sha256"]]
    write_json(path, cache)
