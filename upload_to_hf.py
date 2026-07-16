"""
Upload project data to HuggingFace dataset: Lumos-Jiateng/Proactive_Design_Assistant

Usage:
    python upload_to_hf.py

Token is read automatically from the `tokens` file at the project root.
You can also override with:  python upload_to_hf.py --token hf_xxx
Or set the HF_TOKEN environment variable.

What gets zipped and uploaded:
    profiling_solutions.zip          — User_Modeling/profiling/*_solutions.json
    profiling_assets.zip             — User_Modeling/profiling/assets_generation/
                                        (images/, mapping.json, logs)
    resampling_training.zip          — User_Modeling/resampling/training/
    resampling_testing.zip           — User_Modeling/resampling/testing/
    design_space_enumeration.zip     — Data_Creation/Design_space_Enumeration/
    design_space_augmentation.zip    — Data_Creation/Design_space_Augmentation/outputs/
    design_taxonomy.zip              — Data_Creation/design_taxonomy.json
    results_<level>.zip (one per)    — Results/<level>_explicit/
                                        (e.g. results_10_explicit.zip, results_30_explicit.zip, ...)
"""

import argparse
import os
import zipfile
from pathlib import Path
from typing import Optional
from huggingface_hub import HfApi


def read_token_from_file(tokens_path: Path) -> Optional[str]:
    """Parse `huggingface:hf_xxx` from the tokens file."""
    if not tokens_path.exists():
        return None
    for line in tokens_path.read_text().splitlines():
        if line.startswith("huggingface:"):
            value = line.split(":", 1)[1].strip()
            return value if value else None
    return None

REPO_ID = "Lumos-Jiateng/Proactive_Design_Assistant"
BASE = Path(__file__).parent
TMP = BASE / ".hf_upload_tmp"


def zip_dir(zip_path: Path, source: Path, arcname_prefix: str = "") -> None:
    """Zip a directory into zip_path, preserving relative structure."""
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for file in sorted(source.rglob("*")):
            if file.is_file():
                arcname = arcname_prefix + str(file.relative_to(source))
                zf.write(file, arcname)
    print(f"  Created {zip_path.name} ({zip_path.stat().st_size / 1e6:.1f} MB)")


def zip_files(zip_path: Path, files: list[Path], arcname_prefix: str = "") -> None:
    """Zip a list of individual files."""
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            if f.is_file():
                zf.write(f, arcname_prefix + f.name)
    print(f"  Created {zip_path.name} ({zip_path.stat().st_size / 1e6:.1f} MB)")


def build_zips() -> list[Path]:
    TMP.mkdir(exist_ok=True)
    zips = []

    # 1. Profiling solution JSONs
    solutions = sorted(
        (BASE / "User_Modeling" / "profiling").glob("*_solutions.json")
    )
    if solutions:
        p = TMP / "profiling_solutions.zip"
        zip_files(p, solutions, arcname_prefix="profiling_solutions/")
        zips.append(p)

    # 2. Profiling assets (images + mapping + logs)
    assets_dir = BASE / "User_Modeling" / "profiling" / "assets_generation"
    if assets_dir.exists():
        p = TMP / "profiling_assets.zip"
        # Exclude the Python generation script (that lives in git)
        with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in sorted(assets_dir.rglob("*")):
                if f.is_file() and f.suffix != ".py":
                    zf.write(f, "profiling_assets/" + str(f.relative_to(assets_dir)))
        print(f"  Created {p.name} ({p.stat().st_size / 1e6:.1f} MB)")
        zips.append(p)

    # 3. Resampling training split
    train_dir = BASE / "User_Modeling" / "resampling" / "training"
    if train_dir.exists():
        p = TMP / "resampling_training.zip"
        zip_dir(p, train_dir, arcname_prefix="resampling_training/")
        zips.append(p)

    # 4. Resampling testing split
    test_dir = BASE / "User_Modeling" / "resampling" / "testing"
    if test_dir.exists():
        p = TMP / "resampling_testing.zip"
        zip_dir(p, test_dir, arcname_prefix="resampling_testing/")
        zips.append(p)

    # 5. Design space enumeration JSONs (including excluded/)
    enum_dir = BASE / "Data_Creation" / "Design_space_Enumeration"
    if enum_dir.exists():
        p = TMP / "design_space_enumeration.zip"
        files = [f for f in enum_dir.rglob("*.json")]
        zip_files(p, files, arcname_prefix="")
        zips.append(p)

    # 6. Design space augmentation outputs
    aug_out = BASE / "Data_Creation" / "Design_space_Augmentation" / "outputs"
    if aug_out.exists():
        p = TMP / "design_space_augmentation.zip"
        zip_dir(p, aug_out, arcname_prefix="augmentation_outputs/")
        zips.append(p)

    # 7. Design taxonomy
    taxonomy = BASE / "Data_Creation" / "design_taxonomy.json"
    if taxonomy.exists():
        p = TMP / "design_taxonomy.zip"
        zip_files(p, [taxonomy], arcname_prefix="")
        zips.append(p)

    # 8. Results trajectories, one zip per explicit level
    results_dir = BASE / "Results"
    if results_dir.exists():
        for level_dir in sorted(results_dir.glob("*_explicit")):
            if level_dir.is_dir():
                p = TMP / f"results_{level_dir.name}.zip"
                zip_dir(p, level_dir, arcname_prefix=f"{level_dir.name}/")
                zips.append(p)

    return zips


def upload(zips: list, token: Optional[str]) -> None:
    api = HfApi(token=token)

    print(f"\nCreating/verifying dataset repo: {REPO_ID}")
    api.create_repo(repo_id=REPO_ID, repo_type="dataset", exist_ok=True)

    for zip_path in zips:
        print(f"Uploading {zip_path.name} …")
        api.upload_file(
            path_or_fileobj=str(zip_path),
            path_in_repo=zip_path.name,
            repo_id=REPO_ID,
            repo_type="dataset",
        )
        print(f"  Done: {zip_path.name}")


def cleanup() -> None:
    import shutil
    if TMP.exists():
        shutil.rmtree(TMP)
        print("Cleaned up temporary zip files.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload project data to HuggingFace")
    parser.add_argument("--token", default=None, help="HuggingFace API token (overrides tokens file and HF_TOKEN env)")
    parser.add_argument("--no-cleanup", action="store_true", help="Keep zip files after upload")
    args = parser.parse_args()

    token: Optional[str] = (
        args.token
        or os.getenv("HF_TOKEN")
        or read_token_from_file(BASE / "tokens")
    )
    if not token:
        print("No HuggingFace token found. Provide one via --token, HF_TOKEN env, or the tokens file.")
        raise SystemExit(1)

    print("=== Building zip archives ===")
    zips = build_zips()
    total_mb = sum(z.stat().st_size for z in zips) / 1e6
    print(f"\nTotal upload size: {total_mb:.1f} MB across {len(zips)} files")

    print("\n=== Uploading to HuggingFace ===")
    upload(zips, token)

    if not args.no_cleanup:
        cleanup()

    print("\nAll done! Dataset at: https://huggingface.co/datasets/" + REPO_ID)


if __name__ == "__main__":
    main()
