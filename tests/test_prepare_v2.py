import hashlib
import json
import random
import tempfile
import unittest
from pathlib import Path

import yaml
from PIL import Image

from scripts.common import write_csv
from scripts.custom_annotation import AnnotationProject
from scripts.model_training import write_json
from scripts.prepare_dataset import MANIFEST as V1_FIELDS, approval_digest, digest
from scripts.prepare_v2 import (CLASSES, CONFIG, LICENSES, MANIFEST, PUBLIC_EXCLUSIONS, PUBLIC_EXCLUSIONS_FILE,
                                build, deterministic_json, development_digest, development_preflight, group_rows, load_new, read_yaml,
                                register_public_training_exclusion, rights_register, table, test_seal, verify_bundle)
from scripts.v2_acquisition import coco_drafts
from scripts.public_workflow import register_external_rights, stage_custom, stage_custom_bundles
from scripts.rights_quarantine import PINTEREST_QUARANTINE
from scripts.v2_benchmark import MODE, build_benchmark, verify_benchmark
from scripts.v2_benchmark_runs import development_runtime, evaluation_runtime, freeze_selection, validation_evidence


class Phase8BTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.staging = self.base / "staging"
        self.staging.mkdir()
        self.rights = self.staging / "licenses.csv"
        self.manifest = self.staging / "inputs.csv"
        self.lock = self.base / "test.json"
        self.v1 = self.base / "v1"
        self.config = read_yaml(CONFIG)
        self.config["expected_diagnostic_images"] = 1
        write_csv(self.rights, LICENSES, [
            dict(source=source, owner="Synthetic fixture generator", version="1", license="CC0-1.0",
                 license_url="https://creativecommons.org/publicdomain/zero/1.0/", attribution="Fixture",
                 scope="private_training", per_image="yes" if source == "public" else "no",
                 reviewed_by="fixture", reviewed_on="2026-12-10", evidence="generated test image")
            for source in ("custom", "baseline", "public")
        ])
        self.roles = []
        self.add("train-custom", 10, "train")
        self.add("val-custom", 12, "val")
        self.add("holdout", 13, "test")
        self.add("previous-diagnostic", 14, "diagnostic")
        self.add("negative", 15, "train", scene="negative")
        self.make_baseline()
        self.save()

    @staticmethod
    def picture(path, seed):
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.frombytes("RGB", (64, 48), random.Random(seed).randbytes(64 * 48 * 3)).save(path)

    def add(self, name, seed, role, *, scene="single", **changes):
        self.picture(self.staging / f"{name}.png", seed)
        label = f"{name}.txt" if role != "diagnostic" else ""
        if label:
            (self.staging / label).write_text("" if scene == "negative" else "0 .5 .5 .2 .25\n")
        row = dict(id=name, source="custom", role=role, image=f"{name}.png", label=label,
                   capture_session=f"session/{name}", original_id=f"capture/{name}", product_groups="",
                   lineage="original", scene=scene if label else "", annotation_review="test-review" if label else "",
                   rights_ref="")
        row.update(changes)
        self.roles.append(row)
        return row

    def save(self):
        write_csv(self.manifest, MANIFEST, self.roles)

    def make_baseline(self, *, full_coverage=False):
        records, counts = [], {}
        for i, split in enumerate(("train", "val", "test")):
            name = f"baseline-{split}.png"
            image = self.v1 / f"images/{split}/{name}"
            label = self.v1 / f"labels/{split}/baseline-{split}.txt"
            label.parent.mkdir(parents=True, exist_ok=True)
            self.picture(image, i + 101)
            boxes = len(CLASSES) if split == "train" or full_coverage else 1
            label.write_text("".join(f"{cls} .5 .5 .3 .3\n" for cls in range(boxes)))
            records.append(dict(file=name, dataset="baseline", source_split=split, source_image=name,
                                group=split, split=split, augmented=False, sha256=digest(image),
                                label_sha256=digest(label), boxes=boxes, inclusion_basis="fixture",
                                evaluation_lineage="unverified"))
            counts[split] = {"images": 1, "boxes": boxes}
        write_csv(self.v1 / "dataset_manifest.csv", V1_FIELDS, records)
        (self.v1 / "data.yaml").write_text(yaml.safe_dump({"names": list(CLASSES)}))
        (self.v1 / "review_config.yaml").write_text("review_mode: fixture\n")
        approved = approval_digest(self.v1)
        write_json(self.v1 / "approval.json", {"approved_digest": approved})
        self.spec = dict(sha256=approved, splits=counts, groups=3)

    def seal(self):
        rights = rights_register(self.rights)
        seal = test_seal(load_new(self.staging, self.manifest, rights, only_test=True), rights)
        write_json(self.lock, seal)
        return seal["sha256"]

    def build(self, sha, output="v2"):
        dest = self.base / output
        result = build(self.v1, self.staging, self.manifest, self.rights, self.lock, sha, dest,
                       baseline_spec=self.spec, config=self.config)
        return result, dest

    def test_coverage_preflight_does_not_use_v1_evaluation_as_v2_holdout(self):
        args, _ = self.admitted_milk()
        register_public_training_exclusion(self.staging, **args)
        report = development_preflight(self.v1, self.staging, config=self.config, baseline_spec=self.spec)
        baseline = report["v1_and_admitted_public"]
        self.assertEqual(baseline["images"], {"train": 1, "val": 0, "test": 0})
        self.assertEqual(set(baseline["coverage_gaps"]["val"]), set(CLASSES))
        self.assertEqual(set(baseline["coverage_gaps"]["test"]), set(CLASSES))
        self.assertEqual(report["all_current_eligible_intake"]["images"]["test"], 1)
        self.assertEqual(report["status"], "coverage_only_test_seal_not_checked")
        self.assertFalse(self.lock.exists())

    def benchmark(self, name, *, allow_historical=True):
        quarantine = self.staging / PINTEREST_QUARANTINE
        if not quarantine.exists():
            write_json(quarantine, [dict(candidate_id="drive:" + "1" * 20, sha256="1" * 64,
                                         discovery_platform="Pinterest", usage_rights="unverified")])
        output = self.base / name
        policy = dict(mode=MODE, expected_pinterest_hashes=1, allow_historical_unverified_lineage=allow_historical)
        return build_benchmark(self.v1, self.staging, output, policy=policy, config=self.config,
                               baseline_spec=self.spec), output

    def test_historical_benchmark_keeps_v1_splits_and_protects_train(self):
        with self.assertRaisesRegex(ValueError, "Register all Pinterest"):
            build_benchmark(self.v1, self.staging, self.base / "missing-quarantine", config=self.config,
                            baseline_spec=self.spec)
        row = self.add("public-copy", 102, "train", source="public", annotation_review="public_batch:fixture")
        label = self.staging / row["label"]
        label.write_text("0 .5 .5 .3 .3\n")
        proof = [dict(id=row["id"], source=row["source"], annotation_review=row["annotation_review"],
                      image_sha256=digest(self.staging / row["image"]), label_sha256=digest(label))]
        reference = f"public_review/admission-{hashlib.sha256(deterministic_json(proof)).hexdigest()}.json"
        (self.staging / "public_review").mkdir()
        write_json(self.staging / reference, proof)
        row["rights_ref"] = reference + "#" + row["id"]
        self.save()
        # The benchmark must not open separately staged independent test files.
        (self.staging / "holdout.png").unlink()
        strict, strict_path = self.benchmark("strict", allow_historical=False)
        self.assertFalse(strict["ready"])
        self.assertIn("benchmark_lineage_unverified", (strict_path / "reports/v1_benchmark_audit.csv").read_text())
        receipt, out = self.benchmark("historical")
        self.assertEqual(receipt, verify_benchmark(out, receipt["sha256"], include_test=True))
        summary = json.loads((out / "reports/summary.json").read_text())
        self.assertEqual(summary["images"], {"train": 1, "val": 1, "test": 1})
        self.assertEqual(summary["evaluation_lineage"]["val"], {"unverified": 1})
        self.assertEqual(len(table(out / "reports/class_coverage.csv", ("split", "class", "images", "boxes", "groups"))), 36)
        self.assertIn("overlaps_protected_v1_benchmark_group", (out / "reports/exclusions.csv").read_text())
        self.assertFalse((out / "development/images/test").exists())
        self.assertNotIn("test", read_yaml(out / "development/data.yaml"))
        self.assertEqual(approval_digest(self.v1), self.spec["sha256"])
        self.assertFalse(self.lock.exists())

    def test_benchmark_excludes_unknown_rights_and_cross_benchmark_groups(self):
        validation = self.v1 / "images/val/baseline-val.png"
        test_image = self.v1 / "images/test/baseline-test.png"
        with Image.open(validation) as image:
            image.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(test_image)
        manifest = self.v1 / "dataset_manifest.csv"
        records = table(manifest, V1_FIELDS)
        next(row for row in records if row["split"] == "test")["sha256"] = digest(test_image)
        write_csv(manifest, V1_FIELDS, records)
        self.spec["sha256"] = approval_digest(self.v1)
        write_json(self.v1 / "approval.json", {"approved_digest": self.spec["sha256"]})
        rights = [row for row in table(self.rights, LICENSES) if row["source"] != "baseline"]
        write_csv(self.rights, LICENSES, rights)
        _, out = self.benchmark("cross-group")
        audit = (out / "reports/v1_benchmark_audit.csv").read_text()
        self.assertEqual(audit.count("protected_group_spans_v1_validation_and_test"), 2)
        self.assertEqual(audit.count("baseline_source_rights_unverified"), 2)

    def test_benchmark_test_runtime_requires_frozen_validation_selection(self):
        self.make_baseline(full_coverage=True)
        targets = self.config["collection_targets"]
        targets.update(validation_groups_per_class=1, test_groups_per_class=1, independent_test=1)
        receipt, out = self.benchmark("ready")
        self.assertTrue(receipt["ready"])
        sha = receipt["sha256"]
        test_image = next((out / "benchmark_holdout/images/test").glob("*.png"))
        original = test_image.read_bytes()
        test_image.unlink()
        develop, coverage = development_runtime(out, self.base / "develop-runtime", sha)
        self.assertNotIn("test", read_yaml(develop))
        self.assertEqual(set(coverage), {"train", "val"})
        test_image.write_bytes(original)
        checkpoints, evidence = {}, {}
        for name, score in (("v1_baseline", .9), ("v2n_finetuned", .7), ("v2s_comparison", .7)):
            checkpoints[name] = self.base / f"{name}.pt"
            checkpoints[name].write_bytes(name.encode())
            evidence[name] = self.base / f"{name}.json"
            with self.assertRaisesRegex(ValueError, "benchmark validation"):
                validation_evidence(evidence[name], checkpoints[name], sha, {"split": "test", "map50_95": score})
            validation_evidence(evidence[name], checkpoints[name], sha, {"split": "val", "map50_95": score})
        selection = self.base / "selection.json"
        selected = freeze_selection(selection, sha, checkpoints, evidence)
        self.assertEqual(selected["selected_v2"], "v2n_finetuned")
        with self.assertRaisesRegex(ValueError, "separately recorded"):
            evaluation_runtime(out, self.base / "rejected-runtime", sha, selection=selection,
                               selection_sha256="wrong-sha", checkpoints=checkpoints)
        runtime, _ = evaluation_runtime(out, self.base / "test-runtime", sha, selection=selection,
                                         selection_sha256=selected["sha256"], checkpoints=checkpoints)
        self.assertEqual(read_yaml(runtime)["test"], "images/test")
        checkpoints["v2s_comparison"].write_bytes(b"changed after freeze")
        with self.assertRaisesRegex(ValueError, "changed after selection"):
            evaluation_runtime(out, self.base / "modified-runtime", sha, selection=selection,
                               selection_sha256=selected["sha256"], checkpoints=checkpoints)

    def test_quarantined_bytes_block_train_and_test_aliases(self):
        path = self.staging / PINTEREST_QUARANTINE
        record = dict(candidate_id="drive:" + "1" * 20, sha256=digest(self.staging / "train-custom.png"),
                      discovery_platform="Pinterest", usage_rights="unverified")
        sha = self.seal()
        write_json(path, [record])
        with self.assertRaisesRegex(ValueError, "train-custom is quarantined"):
            self.build(sha)
        write_json(path, [dict(record, sha256=digest(self.staging / "holdout.png"))])
        with self.assertRaisesRegex(ValueError, "holdout is quarantined"):
            self.seal()
        write_json(path, [dict(record, sha256="1" * 64)])
        receipt, dest = self.build(sha)
        self.assertTrue((dest / "development" / PINTEREST_QUARANTINE).is_file())
        self.assertEqual(verify_bundle(dest, sha), receipt)

    def test_build_preserves_source_and_exports_test_separately(self):
        diagnostic_group = self.roles[3]["capture_session"]
        self.add("diagnostic-variant", 25, "train", capture_session=diagnostic_group)
        self.save()
        sha = self.seal()
        receipt, dest = self.build(sha)
        train = table(dest / "development/dataset_manifest.csv", ("id", "split", "lineage"))
        self.assertEqual({row["id"] for row in train}, {"train-custom", "val-custom", "negative", "v1-baseline-train"})
        self.assertIn("overlaps_reserved_diagnostic_or_v1_eval", (dest / "reports/exclusions.csv").read_text())
        self.assertFalse((dest / "development/images/test").exists())
        self.assertFalse((dest / "reports/previews/holdout.jpg").exists())
        self.assertEqual(receipt, verify_bundle(dest, sha))
        self.assertFalse(receipt["review_ready"])
        self.assertEqual(approval_digest(self.v1), self.spec["sha256"])
        self.assertEqual((dest / "development/labels/train/negative.txt").read_text(), "")
        (dest / "locked_evaluation/labels/test/holdout.txt").write_text("1 .5 .5 .2 .2\n")
        with self.assertRaisesRegex(ValueError, "Exported file changed"):
            verify_bundle(dest, sha)

    def test_seal_detects_test_label_changes(self):
        sha = self.seal()
        (self.staging / "holdout.txt").write_text("0 .5 .5 .4 .5\n")
        with self.assertRaisesRegex(ValueError, "Locked test"):
            self.build(sha)
        self.assertFalse((self.base / "v2").exists())

    def test_build_requires_eight_unique_diagnostics_and_holds_them_out(self):
        self.config["expected_diagnostic_images"] = read_yaml(CONFIG)["expected_diagnostic_images"]
        self.assertEqual(self.config["expected_diagnostic_images"], 8)
        diagnostics = [self.add(f"diagnostic-{index}", 30 + index, "diagnostic") for index in range(6)]
        duplicates = [self.add(f"diagnostic-copy-{index}", 30, "diagnostic") for index in range(2)]
        self.save()
        sha = self.seal()
        with self.assertRaisesRegex(ValueError, "at least 8 unique.*Found 7 distinct"):
            self.build(sha)

        self.roles = [row for row in self.roles if row not in duplicates]
        last = self.add("eighth-diagnostic", 44, "diagnostic")
        training_copy = self.add("eighth-diagnostic-in-train", 44, "train")
        self.save()
        _, dest = self.build(sha)
        exclusions = {row["id"]: row["excluded"] for row in table(dest / "reports/exclusions.csv", ("id", "excluded"))}
        for row in [self.roles[3], *diagnostics, last]:
            self.assertEqual(exclusions[row["id"]], "diagnostic")
        self.assertEqual(exclusions[training_copy["id"]], "overlaps_reserved_diagnostic_or_v1_eval")
        self.assertNotIn(training_copy["id"], {row["id"] for row in table(dest / "development/dataset_manifest.csv", ("id",))})
        verify_bundle(dest, sha)

        self.roles.remove(training_copy)
        self.save()
        self.picture(self.staging / "holdout.png", 44)
        with self.assertRaisesRegex(ValueError, "Locked test group"):
            self.build(self.seal(), output="holdout-overlap")

    def admitted_milk(self):
        image_id = "rf_milk_v1-4d446e264a057d90dccb"
        rights = table(self.rights, LICENSES)
        write_csv(self.rights, LICENSES, [*rights, dict(rights[-1], source="rf_milk_v1")])
        row = self.add(image_id, 51, "train", source="rf_milk_v1", annotation_review="public_batch:fixture")
        image = self.staging / row["image"]
        label = self.staging / row["label"]
        proof = [dict(id=image_id, source=row["source"], annotation_review=row["annotation_review"],
                      image_sha256=digest(image), label_sha256=digest(label))]
        filename = hashlib.sha256(deterministic_json(proof)).hexdigest()
        receipt = self.staging / "public_review" / f"admission-{filename}.json"
        receipt.parent.mkdir()
        write_json(receipt, proof)
        row["rights_ref"] = f"{receipt.relative_to(self.staging)}#{image_id}"
        self.save()
        args = dict(image_id=image_id, source=row["source"], reviewer="fixture reviewer", reviewed_on="2026-12-11",
                    reason="Stock photo watermark; image-level usage rights could not be verified.")
        return args, (image, label, receipt, self.manifest, self.rights)

    def test_public_exclusion_preserves_intake_and_blocks_exact_copies(self):
        args, sources = self.admitted_milk()
        self.add("same-image-different-source", 51, "train")
        self.add("other-milk", 52, "train", source="rf_milk_v1", rights_ref="fixture evidence")
        self.save()
        before = [path.read_bytes() for path in sources]
        sha = self.seal()
        with self.assertRaisesRegex(ValueError, "Register the required public training exclusion"):
            self.build(sha)
        record = register_public_training_exclusion(self.staging, **args)
        register = self.staging / PUBLIC_EXCLUSIONS_FILE
        self.assertEqual(table(register, PUBLIC_EXCLUSIONS), [record])
        self.assertEqual(record["sha256"], digest(sources[0]))
        register_before = register.read_bytes()
        self.assertEqual(register_public_training_exclusion(self.staging, **args), record)
        self.assertEqual(register.read_bytes(), register_before)
        with self.assertRaisesRegex(ValueError, "already registered"):
            register_public_training_exclusion(self.staging, **dict(args, reviewer="other reviewer"))

        candidate_receipt, dest = self.build(sha)
        development = dest / "development"
        manifest = table(development / "dataset_manifest.csv", ("id", "sha256"))
        self.assertIn("other-milk", {row["id"] for row in manifest})
        self.assertNotIn(record["sha256"], {row["sha256"] for row in manifest})
        self.assertFalse(list((development / "images").rglob(f"{args['image_id']}.*")))
        self.assertFalse(list((development / "labels").rglob(f"{args['image_id']}.*")))
        audit = table(dest / "reports" / PUBLIC_EXCLUSIONS_FILE, (*PUBLIC_EXCLUSIONS, "matched_id", "match"))
        self.assertEqual({row["matched_id"]: row["match"] for row in audit},
                         {args["image_id"]: "registered_id", "same-image-different-source": "exact_sha256"})
        self.assertTrue(all(row["reason"] == args["reason"] and row["reviewer"] == args["reviewer"] for row in audit))
        self.assertEqual(before, [path.read_bytes() for path in sources])
        self.assertEqual(candidate_receipt, verify_bundle(dest, sha))
        exported = development / PUBLIC_EXCLUSIONS_FILE
        self.assertEqual(exported.read_bytes(), register_before)
        with exported.open("a") as stream:
            stream.write("\n")
        with self.assertRaisesRegex(ValueError, "rights ledger changed"):
            verify_bundle(dest, sha)
        write_csv(exported, PUBLIC_EXCLUSIONS, [dict(record, sha256=manifest[0]["sha256"])])
        candidate_receipt["development_sha256"] = development_digest(development)
        write_json(dest / "candidate.json", candidate_receipt)
        with self.assertRaisesRegex(ValueError, "Export contains a public training exclusion"):
            verify_bundle(dest, sha)

    def test_public_exclusion_rejects_missing_metadata_and_mismatched_bytes(self):
        args, (_, label, *_) = self.admitted_milk()
        with self.assertRaisesRegex(ValueError, "require.*reviewer"):
            register_public_training_exclusion(self.staging, **dict(args, reviewer=" "))
        original = label.read_bytes()
        label.write_text("0 .5 .5 .4 .5\n")
        with self.assertRaisesRegex(ValueError, "changed since review"):
            register_public_training_exclusion(self.staging, **args)
        label.write_bytes(original)
        self.assertFalse((self.staging / PUBLIC_EXCLUSIONS_FILE).exists())
        record = register_public_training_exclusion(self.staging, **args)
        write_csv(self.staging / PUBLIC_EXCLUSIONS_FILE, PUBLIC_EXCLUSIONS, [dict(record, sha256="0" * 64)])
        with self.assertRaisesRegex(ValueError, "does not match its admitted intake row"):
            self.build(self.seal())

    def custom_export(self, role, seed, *, session=None, product=""):
        photo = self.base / f"new-{role}.png"
        self.picture(photo, seed)
        project = AnnotationProject(self.base / f"project-{role}", role)
        project.import_images([photo])
        project.update(0, boxes=[[3, .1, .2, .5, .6]],
                       metadata=dict(capture_session=session or f"session-{role}", original_id=f"original-{role}",
                                     product_groups=product, rights_ref=f"internal:consent-{role}"))
        project.review(0, "fixture reviewer", reviewed_on="2026-12-11", confirmed=True)
        return project.export(self.staging)

    def test_custom_staging_preserves_public_and_diagnostic_rows_through_sealed_build(self):
        args, (_, _, public_receipt, _, _) = self.admitted_milk()
        register_public_training_exclusion(self.staging, **args)
        protected = (public_receipt, self.rights, self.staging / PUBLIC_EXCLUSIONS_FILE)
        initial_files = {path: path.read_bytes() for path in protected}
        initial_rows = table(self.manifest, MANIFEST)
        manifests = {role: self.custom_export(role, seed) for role, seed in (("train", 81), ("val", 82), ("test", 83))}
        preview = stage_custom_bundles(self.staging, ["train", "val"])
        self.assertEqual(preview["admitted_rows"], 0)
        self.assertEqual(preview["custom_exports"]["val"]["class_groups"]["egg"], 1)
        self.assertIn("egg", preview["custom_exports"]["val"]["below_goal"])
        self.assertEqual(table(self.manifest, MANIFEST), initial_rows)
        self.assertEqual(stage_custom_bundles(self.staging, ["train", "val"], admit=True)["admitted_rows"], 2)
        self.assertEqual(stage_custom(self.staging, "test", admit=True)["admitted_rows"], 1)
        self.assertEqual(stage_custom(self.staging, "test", admit=True)["admitted_rows"], 0)
        self.assertTrue(all(row in table(self.manifest, MANIFEST) for row in initial_rows))

        sha = self.seal()
        receipt, dest = self.build(sha)
        for role, export in manifests.items():
            folder = dest / ("locked_evaluation" if role == "test" else "development")
            row, = table(export / "intake.csv", MANIFEST)
            result = {item["id"]: item["split"] for item in table(folder / "dataset_manifest.csv", ("id", "split"))}
            self.assertEqual(result[row["id"]], role)
            proof, = (folder / export.name / "reviews").glob("*.json")
            self.assertIn(proof.name, row["annotation_review"])
        self.assertFalse((dest / "development/custom_test").exists())
        self.assertEqual({path: path.read_bytes() for path in protected}, initial_files)
        self.assertEqual(verify_bundle(dest, sha), receipt)

        test_label, = (manifests["test"] / "labels").glob("*.txt")
        test_label.write_text("3 .5 .5 .4 .4\n")
        with self.assertRaisesRegex(ValueError, "Individual review receipt or reviewed files changed"):
            self.seal()

    def test_custom_preflight_blocks_exact_duplicates_and_cross_role_groups(self):
        self.custom_export("train", 88, product="shared-tube")
        self.custom_export("val", 89, product="shared-tube")
        self.custom_export("test", 88)
        prior = self.manifest.read_bytes()
        result = stage_custom_bundles(self.staging, ["train", "val", "test"])
        conflict, = result["leakage_conflicts"]
        self.assertEqual(conflict["roles"], ["test", "train", "val"])
        self.assertTrue(conflict["exact_duplicate"])
        self.assertIn("product_instance", conflict["evidence"])
        with self.assertRaisesRegex(ValueError, "admission stopped"):
            stage_custom_bundles(self.staging, ["train", "val", "test"], admit=True)
        self.assertEqual(self.manifest.read_bytes(), prior)

    def external_export(self, role, seed, *, creator, series=""):
        package = self.base / f"external-{role}"
        package.mkdir()
        image = package / "photo.png"
        self.picture(image, seed)
        provenance = dict(source_id=f"commons:{seed}", creator=creator, title=f"Fixture {seed}",
                          source_url=f"https://commons.wikimedia.org/wiki/File:fixture-{seed}.png",
                          original_url=f"https://upload.wikimedia.org/wikipedia/commons/a/aa/fixture-{seed}.png",
                          license="CC-BY-4.0", license_url="https://creativecommons.org/licenses/by/4.0/",
                          attribution=f"Fixture {seed} by {creator}", metadata_on="2026-12-11", sha256=digest(image),
                          rights_decision="confirmed", rights_reviewer="fixture", rights_reviewed_on="2026-12-11",
                          source_series=series)
        selection = package / "selection.json"
        write_json(selection, dict(schema=1, role=role, photos=[dict(file=image.name, provenance=provenance,
                                                                   capture_session=f"session-{seed}", product_groups="")]))
        project = AnnotationProject(self.base / f"external-project-{role}", role)
        project.import_external(selection)
        project.update(0, boxes=[[3, .2, .2, .6, .6]])
        project.review(0, "fixture annotation reviewer", reviewed_on="2026-12-11", confirmed=True)
        return project.export(self.staging)

    def test_external_sources_are_sealed_with_individual_rights(self):
        args, (_, _, watermark_receipt, _, _) = self.admitted_milk()
        register_public_training_exclusion(self.staging, **args)
        exclusions = self.staging / PUBLIC_EXCLUSIONS_FILE
        protected = {path: path.read_bytes() for path in (watermark_receipt, exclusions)}
        register_external_rights(self.staging, reviewer="fixture", reviewed_on="2026-12-11")
        result = self.external_export("test", 86, creator="Distinct test fixture")
        self.external_export("train", 87, creator="Distinct training fixture")
        prior = table(self.manifest, MANIFEST)
        with self.assertRaisesRegex(ValueError, "Restore approved V1"):
            stage_custom_bundles(self.staging, ["test"])
        stats = stage_custom_bundles(self.staging, ["train", "test"], admit=True, approved=self.v1,
                                     baseline_spec=self.spec)
        self.assertEqual(stats["admitted_rows"], 2)
        self.assertTrue(all(row in table(self.manifest, MANIFEST) for row in prior))
        sha = self.seal()
        seal = json.loads(self.lock.read_text())
        self.assertEqual(seal["schema"], 2)
        self.assertEqual(set(seal["rights"]), {"custom", "external_photos"})
        receipt, candidate = self.build(sha)
        self.assertEqual(verify_bundle(candidate, sha), receipt)
        proof, = (candidate / "locked_evaluation/custom_test/reviews").glob("*.json")
        self.assertFalse((candidate / "development/custom_test").exists())
        self.assertEqual({path: path.read_bytes() for path in protected}, protected)
        self.assertIn(args["image_id"], (candidate / "reports" / PUBLIC_EXCLUSIONS_FILE).read_text())
        self.roles = table(self.manifest, MANIFEST)
        self.add("later-public", 87, "train", source="public", rights_ref="fixture evidence")
        self.save()
        with self.assertRaisesRegex(ValueError, "overlaps protected input: later-public"):
            self.build(sha, output="after-late-public")
        proof.write_text(proof.read_text().replace("Fixture 86", "Changed provenance"))
        with self.assertRaisesRegex(ValueError, "review receipt or reviewed files changed"):
            verify_bundle(candidate, sha)
        source_proof, = (result / "reviews").glob("*.json")
        source_proof.write_text(source_proof.read_text().replace("confirmed", "unverified"))
        with self.assertRaisesRegex(ValueError, "review receipt or reviewed files changed"):
            self.seal()

    def test_external_preflight_blocks_creator_lineage_and_v1_overlap(self):
        register_external_rights(self.staging, reviewer="fixture", reviewed_on="2026-12-11")
        self.external_export("train", 101, creator="One source author")
        self.external_export("test", 89, creator="One Source Author")
        result = stage_custom_bundles(self.staging, ["train", "test"], approved=self.v1, baseline_spec=self.spec)
        conflict, = result["leakage_conflicts"]
        self.assertEqual(conflict["roles"], ["test", "train"])
        self.assertEqual(conflict["protected_visual_matches"], ["v1-baseline-train"])
        self.assertIn("external_source_lineage", conflict["evidence"])

    def test_test_lineage_and_exact_overlap_fail_closed(self):
        sha = self.seal()
        self.roles[0]["original_id"] = self.roles[2]["original_id"]
        self.save()
        with self.assertRaisesRegex(ValueError, "Locked test group"):
            self.build(sha)
        self.roles[0]["original_id"] = "disjoint"
        self.picture(self.staging / self.roles[0]["image"], 13)
        self.save()
        with self.assertRaisesRegex(ValueError, "Locked test group"):
            self.build(sha)

    def test_dhash_detects_mirrored_duplicates_with_distinct_hashes(self):
        mirrored = self.add("mirrored", 23, "train")
        with Image.open(self.staging / "holdout.png") as image:
            image.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(self.staging / mirrored["image"])
        self.save()
        rows = load_new(self.staging, self.manifest, rights_register(self.rights))
        groups = group_rows(rows, 5)
        self.assertTrue(any({row["id"] for row in group} >= {"holdout", "mirrored"} for group in groups))

    def test_rejects_unreviewed_new_rights_and_augmented_validation(self):
        sha = self.seal()
        self.roles[0]["source"] = "public"
        self.save()
        with self.assertRaisesRegex(ValueError, "per-image rights"):
            self.build(sha)
        self.roles[0]["rights_ref"] = "review recorded for fixture"
        self.roles[1]["lineage"] = "known_augmented"
        self.save()
        with self.assertRaisesRegex(ValueError, "documented original"):
            self.build(sha)

    def test_adaptive_split_is_reproducible_and_keeps_augmentation_in_training(self):
        from scripts.prepare_v2 import assign

        for tag in "abcdef":
            self.add(f"new-{tag}", ord(tag), "development")
        self.add("new-derivative", 119, "development", lineage="known_augmented",
                 original_id="capture/new-a")
        self.save()
        rights = rights_register(self.rights)
        self.config["validation_fraction"] = .4
        outputs = []
        for reverse in (False, True):
            rows = load_new(self.staging, self.manifest, rights)
            groups = group_rows(rows[::-1] if reverse else rows, 5)
            assign(groups, self.config)
            outputs.append({row["id"]: row["split"] for row in rows})
        self.assertEqual(*outputs)
        self.assertEqual(outputs[0]["new-a"], "train")
        self.assertEqual(outputs[0]["new-derivative"], "train")
        self.assertIn("val", {value for key, value in outputs[0].items() if key.startswith("new-")})

    def test_coco_adapter_uses_frozen_class_ids_and_marks_crowd_for_review(self):
        path = self.base / "instances.json"
        write_json(path, dict(
            licenses=[{"id": 4, "name": "CC BY", "url": "https://example.test/license"}],
            categories=[{"id": 53, "name": "apple"}],
            images=[dict(id=101, file_name="000101.jpg", width=100, height=80, license=4,
                         coco_url="https://example.test/image", flickr_url="https://example.test/attribution")],
            annotations=[{"image_id": 101, "category_id": 53, "bbox": [25, 20, 50, 40]},
                         {"image_id": 101, "category_id": 53, "bbox": [0, 0, 20, 30], "iscrowd": 1}],
        ))
        output = self.base / "draft"
        self.assertEqual(coco_drafts(path, output, [4]), {"apple": 1})
        self.assertEqual((output / "draft_labels/000101.txt").read_text(), "0 0.5 0.5 0.5 0.5\n")
        self.assertIn("True,pending_full_image_and_rights_review", (output / "review_candidates.csv").read_text())


if __name__ == "__main__":
    unittest.main()
