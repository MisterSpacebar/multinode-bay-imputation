"""Inventory and restore local bay research datasets without committing raw bytes.

Registry: datasets/registry.json (tracked, directory-level, non-sensitive)
Snapshot: dataset_manifests/<profile>.json (ignored; may reveal source filenames)
Storage: user-controlled directory with the same relative layout as the repo.
No network requests, uploads, deletion, or automatic replacement take place.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "datasets" / "registry.json"
CHUNK = 1024 * 1024


class DatasetError(ValueError):
    pass


def _safe_rel(value: str) -> Path:
    """Reject absolute, traversal, Windows-absolute, or ambiguous snapshot paths."""
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        raise DatasetError(f"Invalid relative path: {value!r}")
    pure = PurePosixPath(value)
    if pure.is_absolute() or any(part in ("", ".", "..") for part in value.split("/")):
        raise DatasetError(f"Unsafe relative path: {value!r}")
    return Path(*pure.parts)


def _within(root: Path, relative: str) -> Path:
    rel = _safe_rel(relative)
    base = root.resolve()
    target = root / rel
    if not target.resolve().is_relative_to(base):
        raise DatasetError(f"Path escapes data root or uses an unsafe symlink: {relative}")
    return target


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def load_registry(path: Path = REGISTRY) -> dict:
    registry = json.loads(path.read_text(encoding="utf-8"))
    if registry.get("schema_version") != 1:
        raise DatasetError("Unsupported registry version")
    groups = registry.get("datasets")
    profiles = registry.get("profiles")
    if not isinstance(groups, dict) or not isinstance(profiles, dict):
        raise DatasetError("Registry requires datasets and profiles objects")
    seen = []
    for name, group in groups.items():
        if not isinstance(group, dict):
            raise DatasetError(f"Invalid dataset group {name}")
        rel = _safe_rel(group["path"]).as_posix()
        if any(rel == other or rel.startswith(other + "/") or other.startswith(rel + "/")
               for other in seen):
            raise DatasetError(f"Overlapping dataset registry roots: {rel}")
        seen.append(rel)
    for profile, names in profiles.items():
        if not isinstance(names, list) or len(set(names)) != len(names):
            raise DatasetError(f"Invalid profile: {profile}")
        if any(name not in groups for name in names):
            raise DatasetError(f"Unknown dataset group in {profile}")
    return registry


def profile_groups(registry: dict, profile: str) -> dict:
    if profile not in registry["profiles"]:
        raise DatasetError(f"Unknown profile {profile!r}; choose {list(registry['profiles'])}")
    return {name: registry["datasets"][name] for name in registry["profiles"][profile]}


def _entries(root: Path, group_path: str) -> list[dict]:
    folder = _within(root, group_path)
    if not folder.exists():
        return []
    if not folder.is_dir():
        raise DatasetError(f"Dataset root is not a directory: {group_path}")
    rows = []
    for path in sorted(folder.rglob("*")):
        if path.is_symlink():
            raise DatasetError(f"Dataset symlinks are not supported: {path}")
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        _within(root, relative)
        rows.append({"path": relative, "size_bytes": path.stat().st_size,
                     "sha256": _sha(path)})
    return rows


def inventory(registry: dict, root: Path, profile: str, allow_partial: bool = False) -> dict:
    groups = profile_groups(registry, profile)
    rows, missing = [], []
    for name, spec in groups.items():
        found = _entries(root, spec["path"])
        if not found:
            missing.append(name)
        rows.extend(found)
    if missing and not allow_partial:
        raise DatasetError("No files in dataset groups: " + ", ".join(missing)
                           + "; use --allow-partial only for an explicitly incomplete snapshot")
    return {
        "schema_version": 1,
        "profile": profile,
        "registry_sha256": _sha(REGISTRY),
        "complete": not missing,
        "missing_groups": missing,
        "files": rows,
        "total_files": len(rows),
        "total_bytes": sum(item["size_bytes"] for item in rows),
        "notes": ("File-level paths may reveal sensitive station metadata; "
                  "keep this manifest out of Git and share only with permission. "
                  "Checksums verify bytes, not sensor validity or scientific provenance.")
    }


def _validate_manifest(registry: dict, manifest: dict) -> list[dict]:
    if manifest.get("schema_version") != 1:
        raise DatasetError("Unsupported manifest schema")
    groups = profile_groups(registry, manifest.get("profile"))
    roots = [spec["path"] for spec in groups.values()]
    rows = manifest.get("files")
    if not isinstance(rows, list):
        raise DatasetError("Manifest must contain a files array")
    if manifest.get("registry_sha256") != _sha(REGISTRY):
        raise DatasetError("Registry SHA changed; regenerate or review the snapshot manifest")
    seen = set()
    for item in rows:
        if not isinstance(item, dict):
            raise DatasetError("Malformed manifest file record")
        rel = _safe_rel(item.get("path")).as_posix()
        if rel in seen or not any(rel.startswith(base + "/") for base in roots):
            raise DatasetError(f"Duplicate or unregistered manifest file: {rel}")
        seen.add(rel)
        if (not isinstance(item.get("size_bytes"), int)
                or isinstance(item["size_bytes"], bool) or item["size_bytes"] < 0):
            raise DatasetError(f"Invalid size for {rel}")
        digest = item.get("sha256")
        if not isinstance(digest, str) or len(digest) != 64 or any(
                c not in "0123456789abcdef" for c in digest):
            raise DatasetError(f"Invalid SHA-256 for {rel}")
    if manifest.get("total_files") != len(rows):
        raise DatasetError("Manifest total_files does not match file list")
    if manifest.get("total_bytes") != sum(item["size_bytes"] for item in rows):
        raise DatasetError("Manifest total_bytes does not match file list")
    if manifest.get("complete") is not True and not isinstance(
            manifest.get("missing_groups"), list):
        raise DatasetError("Incomplete manifest must disclose missing groups")
    return rows


def check(registry: dict, root: Path, manifest: dict) -> dict:
    rows = _validate_manifest(registry, manifest)
    missing, changed, verified = [], [], 0
    for item in rows:
        path = _within(root, item["path"])
        if not path.is_file():
            missing.append(item["path"])
        elif (path.stat().st_size != item["size_bytes"]
              or _sha(path) != item["sha256"]):
            changed.append(item["path"])
        else:
            verified += 1
    # A new untracked CSV can change model inputs without changing any
    # recorded checksum. Treat every unlisted file as a snapshot mismatch.
    expected = {item["path"] for item in rows}
    extra = []
    for spec in profile_groups(registry, manifest["profile"]).values():
        folder = _within(root, spec["path"])
        if not folder.exists():
            continue
        if not folder.is_dir():
            raise DatasetError(f"Dataset root is not a directory: {spec['path']}")
        for candidate in folder.rglob("*"):
            if candidate.is_symlink():
                raise DatasetError(f"Dataset symlinks are not supported: {candidate}")
            if candidate.is_file():
                relative = candidate.relative_to(root).as_posix()
                if relative not in expected:
                    extra.append(relative)
    extra.sort()
    return {"status": "pass" if not (missing or changed or extra) and manifest["complete"] else "incomplete",
            "verified": verified, "expected": len(rows),
            "missing": missing, "modified": changed, "extra": extra,
            "missing_groups_at_snapshot": manifest.get("missing_groups", []),
            "snapshot_complete": bool(manifest.get("complete"))}


def restore(registry: dict, root: Path, source: Path, manifest: dict,
            overwrite: bool = False, dry_run: bool = False) -> dict:
    """Copy from an explicitly provided trusted snapshot root with checksum verification."""
    rows = _validate_manifest(registry, manifest)
    if not source.is_dir():
        raise DatasetError(f"Snapshot source directory is missing: {source}")
    actions = []
    for item in rows:
        src, dst = _within(source, item["path"]), _within(root, item["path"])
        if dst.is_file() and dst.stat().st_size == item["size_bytes"] and _sha(dst) == item["sha256"]:
            continue
        if dst.exists() and not overwrite:
            raise DatasetError(f"Refusing to overwrite modified data: {item['path']}; "
                               "use --overwrite only after reviewing the differences")
        if not src.is_file() or src.stat().st_size != item["size_bytes"] or _sha(src) != item["sha256"]:
            raise DatasetError(f"Snapshot source missing or hash mismatch: {item['path']}")
        actions.append((src, dst, item["path"]))
    if not dry_run:
        for src, dst, rel in actions:
            dst.parent.mkdir(parents=True, exist_ok=True)
            # Write to sibling temp file and atomically replace only after checking the digest.
            fd, temp_name = tempfile.mkstemp(prefix=".bay-restore-", dir=str(dst.parent))
            try:
                with os.fdopen(fd, "wb") as out, src.open("rb") as incoming:
                    shutil.copyfileobj(incoming, out, CHUNK)
                temp = Path(temp_name)
                if _sha(temp) != next(item["sha256"] for item in rows if item["path"] == rel):
                    raise DatasetError(f"Copy checksum mismatch: {rel}")
                os.replace(temp, dst)
            finally:
                if os.path.exists(temp_name):
                    os.unlink(temp_name)
    return {"action": "would_restore" if dry_run else "restored",
            "files": [rel for _, _, rel in actions], "count": len(actions),
            "note": "Original source retained; manifest may be partial"}


def _json(path: Path) -> dict:
    content = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(content, dict):
        raise DatasetError("Expected a JSON object")
    return content


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inventory", "verify", "restore", "prepare"))
    parser.add_argument("--profile", choices=("test", "research", "full"), default="research")
    parser.add_argument("--root", type=Path, default=ROOT, help="Working checkout root")
    parser.add_argument("--manifest", type=Path, help="Ignored version manifest JSON")
    parser.add_argument("--source", type=Path, help="Trusted local snapshot directory for restore/prepare")
    parser.add_argument("--allow-partial", action="store_true",
                        help="Inventory incomplete groups explicitly; not a complete reproducible snapshot")
    parser.add_argument("--overwrite", action="store_true", help="Replace mismatched local files on restore")
    parser.add_argument("--dry-run", action="store_true", help="Validate and plan restoration without copying")
    args = parser.parse_args(argv)
    manifest_path = args.manifest or ROOT / "dataset_manifests" / (args.profile + ".json")
    try:
        registry = load_registry()
        if args.command == "inventory":
            snapshot = inventory(registry, args.root, args.profile, args.allow_partial)
            if not args.dry_run:
                manifest_path.parent.mkdir(parents=True, exist_ok=True)
                manifest_path.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
            result = {"command": "inventory", "manifest": str(manifest_path),
                      "complete": snapshot["complete"], "files": snapshot["total_files"],
                      "bytes": snapshot["total_bytes"], "missing_groups": snapshot["missing_groups"]}
        else:
            if not manifest_path.is_file():
                raise DatasetError(f"Manifest not found: {manifest_path}; create inventory first")
            snapshot = _json(manifest_path)
            if snapshot.get("profile") != args.profile:
                raise DatasetError("Manifest profile does not match --profile")
            if args.command in ("restore", "prepare"):
                if args.source is not None:
                    result = restore(registry, args.root, args.source, snapshot,
                                     args.overwrite, args.dry_run)
                elif args.command == "restore":
                    raise DatasetError("--source is required for restore")
                else:
                    result = {"action": "verify_only", "note": "No --source provided"}
                result["verification"] = check(registry, args.root, snapshot) if not args.dry_run else None
            else:
                result = check(registry, args.root, snapshot)
        print(json.dumps(result, indent=2))
        return 0 if (args.command == "inventory" and result["complete"]) or (
            args.command == "inventory" and args.allow_partial) or (
            args.command in ("restore", "prepare") and args.dry_run) or (
            args.command in ("verify", "prepare", "restore")
            and (result.get("verification", result)).get("status") == "pass") else 1
    except (DatasetError, OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        print(f"Dataset error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
