from pathlib import Path
import json
import csv
import numpy as np

SRC_ROOT = Path("/home/mi2488/hot/datasets/ViMed-PET-CT")
DST_ROOT = Path("/home/mi2488/hot/datasets/ViMed-PET-CTClip-en-bodypart-split")

METADATA_PATH = SRC_ROOT / "metadata.json"
SPLIT_INDEX = DST_ROOT / "split_index.csv"
OUT_CSV = DST_ROOT / "bad_cases.csv"

PARTS = ["head_neck", "chest", "abdomen_pelvis"]

OVERLAP = 20
HEAD_RATIO = 0.20
CHEST_END_RATIO = 0.65


def load_metadata_jsonl(path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_processed(split_index):
    processed = set()
    with split_index.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            processed.add(row["raw_pet_path"])
    return processed


def check_case(row):
    pet_rel = row.get("pet_path")
    report_rel = row.get("report_en_path")

    pet_path = SRC_ROOT / pet_rel if pet_rel else None
    report_path = SRC_ROOT / report_rel if report_rel else None

    if not pet_rel:
        return "missing_pet_path_in_metadata", "", "", ""
    if not report_rel:
        return "missing_report_en_path_in_metadata", "", "", ""

    if not pet_path.exists():
        return "missing_pet_file", "", "", ""

    if not report_path.exists():
        return "missing_report_en_file", "", "", ""

    try:
        z = np.load(pet_path)
        if "data" in z.files:
            vol = z["data"]
        elif len(z.files) == 1:
            vol = z[z.files[0]]
        else:
            return f"unexpected_npz_keys:{z.files}", "", "", ""

        if vol.ndim != 3:
            return f"unexpected_pet_shape:{vol.shape}", "", "", ""

        D, H, W = vol.shape

        if D < 60:
            return f"volume_too_shallow:D={D}", D, H, W

        head_end = round(HEAD_RATIO * D)
        chest_start = max(0, head_end - OVERLAP)
        chest_end = round(CHEST_END_RATIO * D)

        if chest_end <= chest_start + 5:
            return f"invalid_split:D={D},head_end={head_end},chest_start={chest_start},chest_end={chest_end}", D, H, W

    except Exception as e:
        return f"bad_pet_npz:{repr(e)}", "", "", ""

    try:
        obj = json.loads(report_path.read_text(encoding="utf-8", errors="ignore"))
        desc = obj.get("image_description", {})

        missing_parts = []
        for part in PARTS:
            txt = desc.get(part, "")
            if not isinstance(txt, str) or not txt.strip():
                missing_parts.append(part)

        if missing_parts:
            return "missing_report_section:" + ",".join(missing_parts), D, H, W

    except Exception as e:
        return f"bad_report_json:{repr(e)}", D, H, W

    return "unknown_not_processed_but_passes_checks", D, H, W


def main():
    rows = load_metadata_jsonl(METADATA_PATH)
    processed = load_processed(SPLIT_INDEX)

    bad_rows = []

    for row in rows:
        pet_rel = row.get("pet_path")
        if pet_rel not in processed:
            reason, D, H, W = check_case(row)
            bad_rows.append({
                "name": row.get("name", ""),
                "sex": row.get("sex", ""),
                "height_m": row.get("height", ""),
                "weight_kg": row.get("weight", ""),
                "year": row.get("year", ""),
                "pet_path": row.get("pet_path", ""),
                "ct_path": row.get("ct_path", ""),
                "report_path": row.get("report_path", ""),
                "report_en_path": row.get("report_en_path", ""),
                "D": D,
                "H": H,
                "W": W,
                "reason": reason,
            })

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "name", "sex", "height_m", "weight_kg", "year",
            "pet_path", "ct_path", "report_path", "report_en_path",
            "D", "H", "W", "reason",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(bad_rows)

    print("metadata cases:", len(rows))
    print("processed cases:", len(processed))
    print("bad cases:", len(bad_rows))
    print("saved:", OUT_CSV)

    print("\nReason summary:")
    summary = {}
    for r in bad_rows:
        reason = r["reason"]
        summary[reason] = summary.get(reason, 0) + 1

    for k, v in sorted(summary.items(), key=lambda x: -x[1]):
        print(v, "|", k)

    print("\nFirst 30 bad cases:")
    for r in bad_rows[:30]:
        print(r["name"], "|", r["pet_path"], "|", r["reason"])


if __name__ == "__main__":
    main()
