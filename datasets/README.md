# Dataset inventory and reproducibility

The primary scientific models remain in this repository. **Large raw station
exports, checkpoints and generated research data remain local or in private /
user-controlled storage**; GitHub tracks source code, directory-level dataset
definitions and synthetic regression fixtures. This does not move data into
Ollama, install DVC, upload bytes, or modify the legacy loaders.

## Storage layout

The public `datasets/registry.json` defines three profiles:

| Profile | Registered groups | Intended use |
|---|---|---|
| `test` | `tests/fixtures/datasets/` | Synthetic-only CI; never a real accuracy evaluation |
| `research` | `water_data/`, `trustworthy_outputs/` | Observed-only analysis, warnings, GAM and FCM handoffs |
| `full` | Research plus `imputed_output/`, `checkpoints/`, `fcm_v2_outputs/` | Full local training and reproduction |

Folders are referenced at their **existing paths**, so `train.py`,
`preprocess.py` and `trustworthy/*` keep working without code changes.
Subfolders within `water_data/` can be arbitrarily large. Profiles describe
logical directories, not which observations passed QC.

The registry deliberately contains no site-specific filenames, GPS
coordinates, agency credentials, or raw records. Snapshot manifests *do*
contain filenames, sizes and SHA-256 hashes and may expose sensitive station
identifiers: `dataset_manifests/` is Git-ignored.

## Inventory and verify (PowerShell)

From repository root:

```powershell
python -m scripts.datasets inventory --profile research
python -m scripts.datasets verify --profile research
python -m scripts.datasets inventory --profile full
python -m scripts.datasets verify --profile full
```

Default manifests are `dataset_manifests/research.json` and
`dataset_manifests/full.json`. Inventory streams every file in chunks; it
does not load large CSVs into RAM. The manifest records paths relative to the
checkout, byte sizes, checksums, completeness status, and registry fingerprint.

Missing or empty groups fail inventory by default. For an explicitly
incomplete development snapshot:

```powershell
python -m scripts.datasets inventory --profile full --allow-partial
```

An incomplete manifest is clearly marked and cannot produce a successful
`verify` result; use it only for inspection, not as evidence of a
reproducible full run. The tool cannot infer which historical source files
*should* exist merely from a directory-level registry.

## Offline backup and restore

To preserve a version of the data, copy the included dataset directories
*unchanged* to a local disk, network share or user-controlled external store,
keeping the same relative layout. For example, an archive root can contain:

```text
bay-snapshots/
  snapshot-2026-12/
    water_data/
    imputed_output/
    checkpoints/
    trustworthy_outputs/
    fcm_v2_outputs/
```

**Create the manifest from the exact dataset bytes in that snapshot**, or
verify the copied snapshot against the working manifest before relying on it.
The manifest and archived bytes must be retained together. Example:

```powershell
# Working checkout already has the original files and a full manifest.
python -m scripts.datasets verify --profile full

# Check a second working root against the same manifest.
python -m scripts.datasets verify --profile full --root "D:\bay-reproduction"

# Safely preview which files would be restored from a trusted archive.
python -m scripts.datasets restore --profile full --root "D:\bay-reproduction" --source "E:\bay-snapshots\snapshot-2026-12" --dry-run

# Restore only missing files. Existing changed files are protected.
python -m scripts.datasets restore --profile full --root "D:\bay-reproduction" --source "E:\bay-snapshots\snapshot-2026-12"

# Combined optional restore + verify, using a locally supplied snapshot.
python -m scripts.datasets prepare --profile full --root "D:\bay-reproduction" --source "E:\bay-snapshots\snapshot-2026-12"
```

The default manifest is located in the checkout running the tool; copy that
private JSON manifest to the new checkout (under `dataset_manifests/`) before
verifying or restoring. Restore validates every listed source checksum
**before** copying, writes via a temporary sibling file, and only overwrites
modified files when `--overwrite` is explicitly supplied. Review source and
destination carefully before using that option. The CLI does **not** fetch
URLs, authenticate to clouds, synchronize or back up automatically; the
external snapshot copy is a separate, user-controlled step.

## Tests

```powershell
python -m unittest discover -s tests -p "test_dataset_registry.py" -v
python -m scripts.datasets inventory --profile test
python -m scripts.datasets verify --profile test
```

GitHub Actions tests only synthetic data, plus the existing trustworthy and
FCM suites. CI has **no access** to local private historical measurements.
Run the existing real-data regression checks on your computer before
interpreting scientific changes (for example,
`TRUSTWORTHY_REAL_OUTPUTS` for the warning-evaluation pipeline).

## Future optional upgrades

- Add a source-and-access metadata file for each acquired public archive,
  with original URLs, license, sampling interval, depth/datum and acquisition
  timestamps. Do not publish private identifiers or restricted source data.
- Add explicit checksum-verified agency download adapters when their public
  archive APIs and permitted redistribution are established.
- Add DVC plus a configured remote for large, hard-to-reconstruct snapshots
  **only when an actual storage target and access policy are available**. DVC
  is not a prerequisite for this PR and is deliberately not installed here.
- If the main sensor archive changes, generate a new dated snapshot and
  manifest; never silently replace files for an existing published scientific
  result. SHA-256 proves file identity, not observation quality, model validity,
  or that source publication times were known at forecast issuance.
