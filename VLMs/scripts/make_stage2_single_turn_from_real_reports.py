import argparse
import csv
import hashlib
import json
import random
import re
from pathlib import Path


BODY_PARTS = ["head_neck", "chest", "abdomen_pelvis"]

PROMPTS = [
    "<image>\nPlease write a detailed medical report for this image.",
    "<image>\nWhat are the main findings in this medical image?",
]


def clean_text(text: str) -> str:
    text = str(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def flatten_strings(obj, out):
    if obj is None:
        return

    if isinstance(obj, str):
        s = clean_text(obj)
        if s:
            out.append(s)

    elif isinstance(obj, list):
        for x in obj:
            flatten_strings(x, out)

    elif isinstance(obj, dict):
        preferred = [
            "report", "text", "content", "value",
            "findings", "finding", "impression", "conclusion",
            "description", "body", "english", "en",
        ]

        before = len(out)
        for k in preferred:
            if k in obj:
                flatten_strings(obj[k], out)

        # 如果 preferred keys 没提取到任何内容，就递归所有字段
        if len(out) == before:
            for _, v in obj.items():
                flatten_strings(v, out)


def read_report_text(path: Path) -> str:
    if path.suffix.lower() == ".json":
        data = json.load(open(path, encoding="utf-8"))
        parts = []
        flatten_strings(data, parts)

        seen = set()
        unique = []
        for p in parts:
            if p not in seen:
                unique.append(p)
                seen.add(p)

        return clean_text("\n".join(unique))

    if path.suffix.lower() in [".txt", ".md"]:
        return clean_text(path.read_text(encoding="utf-8"))

    return ""


def choose_prompt(sample_id: str) -> str:
    h = int(hashlib.md5(sample_id.encode("utf-8")).hexdigest(), 16)
    return PROMPTS[h % len(PROMPTS)]


def find_report_path(root: Path, out_year: str, month: str, body_part: str, case_id: str):
    candidates = [
        root / out_year / month / "reports" / body_part / f"{case_id}.json",
        root / out_year / month / "reports" / body_part / f"{case_id}.txt",
        root / out_year / month / "reports_en" / body_part / f"{case_id}.json",
        root / out_year / month / "reports_en" / body_part / f"{case_id}.txt",
    ]

    for p in candidates:
        if p.exists():
            return p

    return None


def safe_id(text: str) -> str:
    text = text.replace("/", "_").replace("\\", "_").replace(" ", "_")
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text)


def make_one_sample(root: Path, row: dict, body_part: str):
    out_year = row["out_year"]
    month = row["month"]
    case_id = row["case_id"]

    rel_image = Path(out_year) / month / "images" / body_part / f"{case_id}.npy"
    image_path = root / rel_image

    if not image_path.exists():
        return None, "missing_image", str(rel_image)

    report_path = find_report_path(root, out_year, month, body_part, case_id)
    if report_path is None:
        expected = Path(out_year) / month / "reports" / body_part / f"{case_id}.json"
        return None, "missing_report", str(expected)

    report_text = read_report_text(report_path)
    if not report_text:
        return None, "empty_report", str(report_path)

    sample_id = safe_id(f"{out_year}_{month}_{case_id}_{body_part}")

    sample = {
        "id": sample_id,
        "image": str(rel_image),
        "conversations": [
            {
                "from": "human",
                "value": choose_prompt(sample_id),
            },
            {
                "from": "gpt",
                "value": report_text,
            },
        ],
    }

    return sample, None, None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        default="/home/mi2488/hot/datasets/ViMed-PET-CTClip-en-bodypart-split",
    )
    parser.add_argument(
        "--out_dir",
        default="/home/mi2488/hot/projects/ViPET-ReportGen/VLMs/data_example/stage2_real_reports",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_cases", type=int, default=1857)
    parser.add_argument("--val_cases", type=int, default=325)
    args = parser.parse_args()

    root = Path(args.root)
    split_csv = root / "split_index.csv"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = list(csv.DictReader(open(split_csv, newline="", encoding="utf-8")))

    # case-level split：用 out_year/month/case_id 保证唯一
    case_keys = [
        f'{r["out_year"]}/{r["month"]}/{r["case_id"]}'
        for r in rows
    ]

    # 去重但保持排序
    case_keys = sorted(set(case_keys))

    rng = random.Random(args.seed)
    rng.shuffle(case_keys)

    train_keys = set(case_keys[:args.train_cases])
    val_keys = set(case_keys[args.train_cases:args.train_cases + args.val_cases])
    test_keys = set(case_keys[args.train_cases + args.val_cases:])

    train, val, test, all_samples = [], [], [], []

    missing_images = []
    missing_reports = []
    empty_reports = []

    for row in rows:
        case_key = f'{row["out_year"]}/{row["month"]}/{row["case_id"]}'

        for bp in BODY_PARTS:
            sample, err_type, err_value = make_one_sample(root, row, bp)

            if err_type == "missing_image":
                missing_images.append(err_value)
                continue
            if err_type == "missing_report":
                missing_reports.append(err_value)
                continue
            if err_type == "empty_report":
                empty_reports.append(err_value)
                continue

            all_samples.append(sample)

            if case_key in train_keys:
                train.append(sample)
            elif case_key in val_keys:
                val.append(sample)
            else:
                test.append(sample)

    outputs = {
        "stage2_train_single_turn.json": train,
        "stage2_val_single_turn.json": val,
        "stage2_test_single_turn.json": test,
        "stage2_all_single_turn.json": all_samples,
    }

    for name, data in outputs.items():
        path = out_dir / name
        json.dump(data, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print(f"written {path}: {len(data)} samples")

    stats = {
        "num_csv_rows": len(rows),
        "num_unique_cases": len(case_keys),
        "num_samples": len(all_samples),
        "missing_images": len(missing_images),
        "missing_reports": len(missing_reports),
        "empty_reports": len(empty_reports),
        "first_missing_images": missing_images[:20],
        "first_missing_reports": missing_reports[:20],
        "first_empty_reports": empty_reports[:20],
        "train_cases": len(train_keys),
        "val_cases": len(val_keys),
        "test_cases": len(test_keys),
        "train_samples": len(train),
        "val_samples": len(val),
        "test_samples": len(test),
        "seed": args.seed,
        "note": "Stage 2 single-turn data generated from real body-part reports. Split is case-level.",
    }

    json.dump(
        stats,
        open(out_dir / "stage2_generation_stats.json", "w", encoding="utf-8"),
        ensure_ascii=False,
        indent=2,
    )

    print("\nStats:")
    print(json.dumps(stats, ensure_ascii=False, indent=2))

    print("\nFirst train sample preview:")
    if train:
        print(json.dumps(train[0], ensure_ascii=False, indent=2)[:2000])
    else:
        print("NO TRAIN SAMPLE")


if __name__ == "__main__":
    main()
