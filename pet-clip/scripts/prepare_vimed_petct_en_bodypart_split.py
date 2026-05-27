from pathlib import Path
import argparse
import csv
import json
import re
import shutil

import numpy as np


PARTS = ["head_neck", "chest", "abdomen_pelvis"]


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Prepare ViMed-PET-CT English body-part split dataset for CTCLIP training. "
            "This script uses metadata.json as the index, splits PET volumes into "
            "head_neck/chest/abdomen_pelvis, and writes image-report pairs."
        )
    )

    parser.add_argument(
        "--src",
        type=str,
        default="/home/mi2488/hot/datasets/ViMed-PET-CT",
        help="Original ViMed-PET-CT root directory.",
    )

    parser.add_argument(
        "--dst",
        type=str,
        default="/home/mi2488/hot/datasets/ViMed-PET-CTClip-en-bodypart-split",
        help="Output CTCLIP-style dataset directory.",
    )

    parser.add_argument(
        "--metadata",
        type=str,
        default=None,
        help="Path to metadata.json. Default: <src>/metadata.json",
    )

    parser.add_argument(
        "--overlap",
        type=int,
        default=20,
        help="Number of overlapping slices between neighboring regions. Paper uses 20.",
    )

    parser.add_argument(
        "--head-ratio",
        type=float,
        default=0.20,
        help="Head-neck end ratio. Paper says head-neck is approximately first 20%.",
    )

    parser.add_argument(
        "--chest-end-ratio",
        type=float,
        default=0.55,
        help=(
            "Chest lower boundary as a fraction of volume depth D. "
            "The paper does not disclose the exact chest-abdomen boundary, "
            "so this is a reproducible assumption."
        ),
    )

    parser.add_argument(
        "--normalize",
        choices=["none", "max"],
        default="none",
        help="PET intensity normalization. Use 'none' for data-format reproduction.",
    )

    parser.add_argument(
        "--reverse-z",
        action="store_true",
        help=(
            "Reverse slice order before splitting. Use only if visual inspection shows "
            "the current order is pelvis-to-head instead of head-to-pelvis."
        ),
    )

    parser.add_argument(
        "--max-cases",
        type=int,
        default=None,
        help="Process only first N valid cases for smoke test.",
    )

    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove output directory before processing.",
    )

    return parser.parse_args()


def load_metadata_jsonl(metadata_path: Path):
    """
    The released metadata.json appears to be JSONL:
    one JSON object per line.

    This function also supports a JSON list, just in case.
    """
    text = metadata_path.read_text(encoding="utf-8", errors="ignore").strip()

    if not text:
        raise ValueError(f"Empty metadata file: {metadata_path}")

    rows = []

    if text.startswith("["):
        obj = json.loads(text)
        if not isinstance(obj, list):
            raise ValueError("metadata JSON array is not a list")
        rows = obj
    else:
        for line_no, line in enumerate(text.splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Bad JSON at line {line_no}: {e}") from e

    return rows


def output_year_name(raw_year_name: str) -> str:
    """
    Convert PETCT2017 -> PETCT 2017, matching the README-style output.
    """
    m = re.match(r"PETCT\s*(\d{4})", raw_year_name)
    if m:
        return f"PETCT {m.group(1)}"
    return raw_year_name


def load_pet_volume(pet_path: Path) -> np.ndarray:
    z = np.load(pet_path)

    if "data" in z.files:
        vol = z["data"]
    elif len(z.files) == 1:
        vol = z[z.files[0]]
    else:
        raise ValueError(f"Unexpected NPZ keys in {pet_path}: {z.files}")

    if vol.ndim != 3:
        raise ValueError(f"Expected 3D PET volume, got shape {vol.shape} in {pet_path}")

    return vol


def load_english_bodypart_reports(report_path: Path) -> dict:
    obj = json.loads(report_path.read_text(encoding="utf-8", errors="ignore"))
    desc = obj.get("image_description", {})

    reports = {
        "head_neck": desc.get("head_neck", "").strip(),
        "chest": desc.get("chest", "").strip(),
        "abdomen_pelvis": desc.get("abdomen_pelvis", "").strip(),
    }

    return reports


def split_volume_depth_proportional(
    vol: np.ndarray,
    overlap: int = 20,
    head_ratio: float = 0.20,
    chest_end_ratio: float = 0.55,
):
    """
    Depth-proportional fallback split.

    Paper-disclosed rules we preserve:
    - 3 regions: head_neck, chest, abdomen_pelvis
    - 20-slice overlap between neighboring regions
    - head_neck approximately first 20%

    Not fully disclosed in the paper:
    - exact patient-height-based boundary formula
    - exact chest-abdomen boundary

    Since released PET NPZ files contain only 'data' and no z-spacing, we cannot
    convert patient height in meters to slice indices physically. Therefore we use
    D = number of slices as the scan-depth proxy and record split_mode in CSV.
    """
    D = int(vol.shape[0])

    if D < 60:
        raise ValueError(f"Volume too shallow for reliable split: D={D}")

    head_end = int(round(head_ratio * D))
    chest_start = max(0, head_end - overlap)

    chest_end = int(round(chest_end_ratio * D))
    if chest_end <= chest_start + 5:
        raise ValueError(
            f"Invalid split: D={D}, head_end={head_end}, "
            f"chest_start={chest_start}, chest_end={chest_end}"
        )

    abdomen_start = max(0, chest_end - overlap)

    head_end = min(max(head_end, 1), D)
    chest_start = min(max(chest_start, 0), D - 1)
    chest_end = min(max(chest_end, chest_start + 1), D)
    abdomen_start = min(max(abdomen_start, 0), D - 1)

    ranges = {
        "head_neck": (0, head_end),
        "chest": (chest_start, chest_end),
        "abdomen_pelvis": (abdomen_start, D),
    }

    split_vols = {
        part: vol[start:end]
        for part, (start, end) in ranges.items()
    }

    return split_vols, ranges


def save_case(dst_root: Path, out_year: str, month_name: str, stem: str, split_vols: dict, reports: dict):
    """
    Save one case into README-style CTCLIP format.
    """
    for part in PARTS:
        text = reports.get(part, "").strip()
        if not text:
            raise ValueError(f"Missing report section: {part}")

        img_dir = dst_root / out_year / month_name / "images" / part
        rep_dir = dst_root / out_year / month_name / "reports" / part

        img_dir.mkdir(parents=True, exist_ok=True)
        rep_dir.mkdir(parents=True, exist_ok=True)

        np.save(img_dir / f"{stem}.npy", split_vols[part])
        (rep_dir / f"{stem}.txt").write_text(text, encoding="utf-8")


def main():
    args = parse_args()

    src_root = Path(args.src)
    dst_root = Path(args.dst)
    metadata_path = Path(args.metadata) if args.metadata else src_root / "metadata.json"

    if not src_root.exists():
        raise FileNotFoundError(f"Source root does not exist: {src_root}")

    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file does not exist: {metadata_path}")

    if args.clean and dst_root.exists():
        print(f"[Clean] Removing existing output directory: {dst_root}")
        shutil.rmtree(dst_root)

    dst_root.mkdir(parents=True, exist_ok=True)

    rows = load_metadata_jsonl(metadata_path)

    print("Source root:", src_root)
    print("Metadata:", metadata_path)
    print("Output root:", dst_root)
    print("Metadata rows:", len(rows))
    print("Split settings:")
    print(f"  overlap = {args.overlap}")
    print(f"  head_ratio = {args.head_ratio}")
    print(f"  chest_end_ratio = {args.chest_end_ratio}")
    print(f"  normalize = {args.normalize}")
    print(f"  reverse_z = {args.reverse_z}")
    print("  split_mode = depth_ratio_fallback_no_spacing")

    split_index_path = dst_root / "split_index.csv"

    processed = 0
    skipped_missing_file = 0
    skipped_bad_case = 0

    with split_index_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "name",
            "sex",
            "height_m",
            "weight_kg",
            "year",
            "raw_pet_path",
            "raw_report_en_path",
            "out_year",
            "month",
            "case_id",
            "D",
            "H",
            "W",
            "split_mode",
            "head_neck_start",
            "head_neck_end",
            "head_neck_depth",
            "chest_start",
            "chest_end",
            "chest_depth",
            "abdomen_pelvis_start",
            "abdomen_pelvis_end",
            "abdomen_pelvis_depth",
            "overlap",
            "head_ratio",
            "chest_end_ratio",
            "normalize",
            "reverse_z",
        ]

        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            try:
                pet_rel = row.get("pet_path")
                report_rel = row.get("report_en_path")

                if not pet_rel or not report_rel:
                    skipped_missing_file += 1
                    continue

                pet_path = src_root / pet_rel
                report_path = src_root / report_rel

                if not pet_path.exists():
                    print(f"[Skip] Missing PET: {pet_path}")
                    skipped_missing_file += 1
                    continue

                if not report_path.exists():
                    print(f"[Skip] Missing English report: {report_path}")
                    skipped_missing_file += 1
                    continue

                vol = load_pet_volume(pet_path)

                if args.reverse_z:
                    vol = vol[::-1].copy()

                if args.normalize == "max":
                    vol = vol.astype(np.float32)
                    vmax = float(vol.max())
                    if vmax > 0:
                        vol = vol / vmax
                else:
                    vol = np.asarray(vol)

                reports = load_english_bodypart_reports(report_path)

                split_vols, ranges = split_volume_depth_proportional(
                    vol,
                    overlap=args.overlap,
                    head_ratio=args.head_ratio,
                    chest_end_ratio=args.chest_end_ratio,
                )

                raw_year = Path(pet_rel).parts[0]       # PETCT2017
                month_name = Path(pet_rel).parts[1]     # THANG 8
                stem = Path(pet_rel).stem               # day_1_patient_0
                out_year = output_year_name(raw_year)

                save_case(
                    dst_root=dst_root,
                    out_year=out_year,
                    month_name=month_name,
                    stem=stem,
                    split_vols=split_vols,
                    reports=reports,
                )

                D, H, W = vol.shape

                writer.writerow({
                    "name": row.get("name", ""),
                    "sex": row.get("sex", ""),
                    "height_m": row.get("height", ""),
                    "weight_kg": row.get("weight", ""),
                    "year": row.get("year", ""),
                    "raw_pet_path": pet_rel,
                    "raw_report_en_path": report_rel,
                    "out_year": out_year,
                    "month": month_name,
                    "case_id": stem,
                    "D": D,
                    "H": H,
                    "W": W,
                    "split_mode": "depth_ratio_fallback_no_spacing",
                    "head_neck_start": ranges["head_neck"][0],
                    "head_neck_end": ranges["head_neck"][1],
                    "head_neck_depth": ranges["head_neck"][1] - ranges["head_neck"][0],
                    "chest_start": ranges["chest"][0],
                    "chest_end": ranges["chest"][1],
                    "chest_depth": ranges["chest"][1] - ranges["chest"][0],
                    "abdomen_pelvis_start": ranges["abdomen_pelvis"][0],
                    "abdomen_pelvis_end": ranges["abdomen_pelvis"][1],
                    "abdomen_pelvis_depth": ranges["abdomen_pelvis"][1] - ranges["abdomen_pelvis"][0],
                    "overlap": args.overlap,
                    "head_ratio": args.head_ratio,
                    "chest_end_ratio": args.chest_end_ratio,
                    "normalize": args.normalize,
                    "reverse_z": args.reverse_z,
                })

                processed += 1
                if processed % 50 == 0:
                    print(f"Processed {processed} cases...")

                if args.max_cases is not None and processed >= args.max_cases:
                    break

            except Exception as e:
                print(f"[Skip] Bad case | {row.get('pet_path', '')} | {repr(e)}")
                skipped_bad_case += 1
                continue

    print("\nDone.")
    print("Processed cases:", processed)
    print("Skipped missing file:", skipped_missing_file)
    print("Skipped bad case:", skipped_bad_case)
    print("Output root:", dst_root)
    print("Split index:", split_index_path)


if __name__ == "__main__":
    main()