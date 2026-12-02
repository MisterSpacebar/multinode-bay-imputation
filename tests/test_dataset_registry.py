"""Synthetic-only tests; never load private station measurements."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from scripts import datasets as ds


class DatasetRegistryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "working"
        self.archive = Path(self.tmp.name) / "archive"
        for root in (self.root, self.archive):
            folder = root / "tests" / "fixtures" / "datasets"
            folder.mkdir(parents=True)
            (folder / "synthetic.csv").write_text(
                "station,date,do_mg_l\nfictional,2026-01-01,7.5\n", encoding="utf-8")
        self.registry = ds.load_registry()

    def test_inventory_verify_restore_and_idempotence(self):
        manifest = ds.inventory(self.registry, self.root, "test")
        self.assertTrue(manifest["complete"])
        self.assertEqual(manifest["total_files"], 1)
        self.assertEqual(ds.check(self.registry, self.root, manifest)["status"], "pass")
        path = self.root / manifest["files"][0]["path"]
        path.unlink()
        self.assertEqual(ds.check(self.registry, self.root, manifest)["missing"], [manifest["files"][0]["path"]])
        plan = ds.restore(self.registry, self.root, self.archive, manifest, dry_run=True)
        self.assertEqual(plan["count"], 1)
        self.assertFalse(path.exists())
        result = ds.restore(self.registry, self.root, self.archive, manifest)
        self.assertEqual(result["count"], 1)
        self.assertEqual(ds.check(self.registry, self.root, manifest)["status"], "pass")
        self.assertEqual(ds.restore(self.registry, self.root, self.archive, manifest)["count"], 0)

    def test_extra_untracked_file_invalidates_snapshot(self):
        manifest = ds.inventory(self.registry, self.root, "test")
        extra = self.root / "tests" / "fixtures" / "datasets" / "unlisted.csv"
        extra.write_text("not in manifest\\n", encoding="utf-8")
        result = ds.check(self.registry, self.root, manifest)
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["extra"], ["tests/fixtures/datasets/unlisted.csv"])
        extra.unlink()
        self.assertEqual(ds.check(self.registry, self.root, manifest)["status"], "pass")

    def test_modified_data_never_overwritten_implicitly(self):
        manifest = ds.inventory(self.registry, self.root, "test")
        path = self.root / manifest["files"][0]["path"]
        path.write_text("changed", encoding="utf-8")
        self.assertEqual(ds.check(self.registry, self.root, manifest)["status"], "incomplete")
        with self.assertRaisesRegex(ds.DatasetError, "Refusing to overwrite"):
            ds.restore(self.registry, self.root, self.archive, manifest)
        ds.restore(self.registry, self.root, self.archive, manifest, overwrite=True)
        self.assertEqual(ds.check(self.registry, self.root, manifest)["status"], "pass")

    def test_snapshot_source_hash_rechecked_before_copy(self):
        manifest = ds.inventory(self.registry, self.root, "test")
        (self.root / manifest["files"][0]["path"]).unlink()
        (self.archive / manifest["files"][0]["path"]).write_text("bad", encoding="utf-8")
        with self.assertRaisesRegex(ds.DatasetError, "hash mismatch"):
            ds.restore(self.registry, self.root, self.archive, manifest)

    def test_traversal_and_unregistered_paths_rejected(self):
        manifest = ds.inventory(self.registry, self.root, "test")
        for bad in ("../secret", "/etc/passwd", "C:/other", "tests/../secret", "tests\\bad"):
            changed = copy.deepcopy(manifest)
            changed["files"][0]["path"] = bad
            with self.subTest(path=bad), self.assertRaises(ds.DatasetError):
                ds.check(self.registry, self.root, changed)

    def test_duplicate_and_bad_checksum_rejected(self):
        manifest = ds.inventory(self.registry, self.root, "test")
        changed = copy.deepcopy(manifest)
        changed["files"] += changed["files"]
        changed["total_files"] += 1
        changed["total_bytes"] *= 2
        with self.assertRaisesRegex(ds.DatasetError, "Duplicate"):
            ds.check(self.registry, self.root, changed)
        changed = copy.deepcopy(manifest)
        changed["files"][0]["sha256"] = "abc"
        with self.assertRaisesRegex(ds.DatasetError, "SHA-256"):
            ds.check(self.registry, self.root, changed)

    def test_incomplete_snapshot_disclosed(self):
        with self.assertRaisesRegex(ds.DatasetError, "No files"):
            ds.inventory(self.registry, self.root, "research")
        manifest = ds.inventory(self.registry, self.root, "research", allow_partial=True)
        self.assertFalse(manifest["complete"])
        self.assertTrue(manifest["missing_groups"])
        self.assertEqual(ds.check(self.registry, self.root, manifest)["status"], "incomplete")

    def test_registry_fingerprint_mismatch_rejected(self):
        manifest = ds.inventory(self.registry, self.root, "test")
        manifest["registry_sha256"] = "0" * 64
        with self.assertRaisesRegex(ds.DatasetError, "Registry SHA"):
            ds.check(self.registry, self.root, manifest)

    def test_cli_test_fixture_from_checkout(self):
        # CI fixture can be inventoried without any private raw files.
        manifest = ds.inventory(self.registry, ds.ROOT, "test")
        self.assertTrue(manifest["complete"])
        self.assertGreaterEqual(manifest["total_files"], 1)


if __name__ == "__main__":
    unittest.main()
