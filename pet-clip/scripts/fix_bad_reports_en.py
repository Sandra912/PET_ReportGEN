from pathlib import Path
import argparse
import csv
import json
import re
import shutil
import unicodedata
from datetime import datetime

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


# Exact Vietnamese-section -> English-section mapping.
# Important rule:
# If the Vietnamese source section is non-empty, the corresponding English section
# must not be kept empty. Such cases are automatically added to target_parts and
# retranslated.
SECTION_MAP = {
    "Đầu - cổ": "head_neck",
    "Lồng ngực": "chest",
    "Ổ bụng - khung chậu": "abdomen_pelvis",
    "Hệ cơ - xương": "musculoskeletal_system",
}

PARTS = list(SECTION_MAP.values())

PART_KEY_ALIASES = {
    "head_neck": [
        "head_neck", "head-neck", "đầu - cổ", "đầu cổ", "dau co",
        "vùng đầu cổ", "vung dau co", "cổ đầu", "co dau"
    ],
    "chest": [
        "chest", "ngực", "nguc", "lồng ngực", "long nguc",
        "vùng ngực", "vung nguc", "ngực phổi", "nguc phoi", "thorax"
    ],
    "abdomen_pelvis": [
        "abdomen_pelvis", "abdomen-pelvis", "abdomen pelvis",
        "ổ bụng - khung chậu", "o bung khung chau",
        "bụng chậu", "bung chau", "ổ bụng", "o bung",
        "bụng và chậu", "bung va chau", "vùng bụng chậu", "vung bung chau",
        "abdomen", "pelvis"
    ],
    "musculoskeletal_system": [
        "musculoskeletal_system", "musculoskeletal-system", "musculoskeletal system",
        "hệ cơ - xương", "he co xuong", "hệ cơ xương", "he co xuong",
        "cơ xương", "co xuong", "xương", "xuong",
        "bone", "bones", "skeletal", "skeleton"
    ],
}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/home/mi2488/hot/datasets/ViMed-PET-CT")
    ap.add_argument("--bad-csv", default="/home/mi2488/hot/datasets/ViMed-PET-CTClip-en-bodypart-split/bad_cases.csv")
    ap.add_argument("--backup-root", default="/home/mi2488/hot/datasets/ViMed-PET-CT/reports_en_bad_backup")
    ap.add_argument("--audit-csv", default="/home/mi2488/hot/datasets/ViMed-PET-CT/reports_en_fix_audit_v2.csv")
    ap.add_argument("--model", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--max-cases", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force-all-parts", action="store_true")
    ap.add_argument("--allow-impression-fallback", action="store_true",
                    help="If a body-part section is missing in Vietnamese image description, use Vietnamese impression as fallback.")
    return ap.parse_args()


def norm_key(s):
    s = str(s).strip().lower()
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = re.sub(r"[_\-]+", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def normalize_text(x):
    if x is None:
        return ""
    if isinstance(x, (list, tuple)):
        x = " ".join(str(i) for i in x)
    elif isinstance(x, dict):
        x = " ".join(str(v) for v in x.values())
    else:
        x = str(x)
    return re.sub(r"\s+", " ", x).strip()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8", errors="ignore"))


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=4), encoding="utf-8")


def get_field(obj, keys):
    for k in keys:
        if k in obj:
            return obj[k]
    nk = {norm_key(k): k for k in obj.keys()}
    for k in keys:
        kk = norm_key(k)
        if kk in nk:
            return obj[nk[kk]]
    return None


def get_vi_image_description(vi_obj):
    return get_field(vi_obj, ["image_description", "Mô tả hình ảnh", "Mo ta hinh anh"])


def get_vi_impression(vi_obj):
    return normalize_text(get_field(vi_obj, ["impression", "Nhận định kết quả", "Nhan dinh ket qua"]))


def extract_vi_part(vi_obj, part):
    """Extract the Vietnamese source text for one standardized English part key."""
    desc = get_vi_image_description(vi_obj)

    if isinstance(desc, dict):
        norm_to_real = {norm_key(k): k for k in desc.keys()}

        # 1) First use the exact SECTION_MAP relation:
        #    "Hệ cơ - xương" -> "musculoskeletal_system", etc.
        for vi_key, en_key in SECTION_MAP.items():
            if en_key == part:
                nk = norm_key(vi_key)
                if nk in norm_to_real:
                    return normalize_text(desc[norm_to_real[nk]])

        # 2) Then use aliases, in case the dataset uses slightly different keys.
        for alias in PART_KEY_ALIASES.get(part, []):
            a = norm_key(alias)
            if a in norm_to_real:
                return normalize_text(desc[norm_to_real[a]])

        # 3) Fuzzy contains fallback.
        for nk, real_k in norm_to_real.items():
            for alias in PART_KEY_ALIASES.get(part, []):
                a = norm_key(alias)
                if a and (a in nk or nk in a):
                    return normalize_text(desc[real_k])

    elif isinstance(desc, str):
        # 如果整个 Mô tả hình ảnh 是字符串，暂不强行切段；后续可加正则抽取。
        return ""

    return ""


def unique_keep_order(items):
    seen = set()
    out = []
    for x in items:
        if x and x not in seen:
            out.append(x)
            seen.add(x)
    return out


def find_missing_parts_from_nonempty_vi(vi_obj, en_desc):
    """Return parts where Vietnamese source is non-empty but English target is empty.

    This enforces:
        src_text = vi_json["Mô tả hình ảnh"][vi_key].strip()
        en_text = en_json["image_description"][en_key].strip()
        if src_text and not en_text: retranslate.
    """
    missing = []
    for vi_key, en_key in SECTION_MAP.items():
        src_text = ""
        vi_desc = get_vi_image_description(vi_obj)
        if isinstance(vi_desc, dict):
            # Use get_field so accented/unaccented variants still match.
            src_text = normalize_text(get_field(vi_desc, [vi_key]))
        else:
            src_text = extract_vi_part(vi_obj, en_key)

        en_text = normalize_text(en_desc.get(en_key, ""))

        if src_text and not en_text:
            print(f"[MISSING] {get_field(vi_obj, ['name', 'Họ tên', 'Ho ten']) or ''}: {vi_key} -> {en_key}")
            missing.append(en_key)

    return missing


def parse_missing_parts(reason):
    if not reason.startswith("missing_report_section:"):
        return []
    items = reason.split(":", 1)[1].split(",")
    return [x.strip().strip('"') for x in items if x.strip() in PARTS]


def split_text(text, max_chars=700):
    text = normalize_text(text)
    if len(text) <= max_chars:
        return [text] if text else []
    sents = re.split(r"(?<=[\.\?\!;:])\s+", text)
    chunks, cur = [], ""
    for s in sents:
        if len(cur) + len(s) + 1 <= max_chars:
            cur = (cur + " " + s).strip()
        else:
            if cur:
                chunks.append(cur)
            cur = s
    if cur:
        chunks.append(cur)
    return chunks


class Translator:
    def __init__(self, model_name):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print("Loading:", model_name)
        print("Device:", self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)
        self.model.eval()
        self.tokenizer.src_lang = "vie_Latn"
        self.forced_bos_token_id = self.tokenizer.convert_tokens_to_ids("eng_Latn")

    @torch.no_grad()
    def translate_one(self, text):
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        out = self.model.generate(
            **inputs,
            forced_bos_token_id=self.forced_bos_token_id,
            max_new_tokens=256,
            num_beams=4,
        )
        return normalize_text(self.tokenizer.batch_decode(out, skip_special_tokens=True)[0])

    def translate(self, text):
        return normalize_text(" ".join(self.translate_one(c) for c in split_text(text)))


def backup_file(src_root, backup_root, en_path):
    rel = en_path.relative_to(src_root)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = backup_root / rel
    backup_path = backup_path.with_suffix(backup_path.suffix + f".bak_{ts}")
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(en_path, backup_path)
    return backup_path


def main():
    args = parse_args()
    src = Path(args.src)
    bad_csv = Path(args.bad_csv)
    backup_root = Path(args.backup_root)
    audit_csv = Path(args.audit_csv)

    rows = []
    with bad_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)

    if args.max_cases:
        rows = rows[:args.max_cases]

    print("Bad cases:", len(rows))
    print("Dry run:", args.dry_run)

    translator = None if args.dry_run else Translator(args.model)

    audit = []

    for i, row in enumerate(rows, 1):
        name = row.get("name", "")
        reason = row.get("reason", "")
        vi_path = src / row["report_path"]
        en_path = src / row["report_en_path"]

        status, error = "", ""
        fixed_parts = []
        backup_path = ""

        try:
            vi_obj = load_json(vi_path)
            en_obj = load_json(en_path)

            en_desc = en_obj.setdefault("image_description", {})

            # Parts selected by bad_cases.csv reason, e.g. missing_report_section:chest.
            reason_parts = parse_missing_parts(reason)

            # New hard check:
            # if Vietnamese source section is non-empty but English target is empty,
            # force this part into the retranslation target list.
            missing_due_to_nonempty_vi = find_missing_parts_from_nonempty_vi(vi_obj, en_desc)

            if args.force_all_parts:
                target_parts = list(PARTS)
            else:
                target_parts = unique_keep_order(reason_parts + missing_due_to_nonempty_vi)

                # Fallback: if bad_cases.csv does not give target parts, fix all empty English fields.
                if not target_parts:
                    target_parts = [p for p in PARTS if not normalize_text(en_desc.get(p, ""))]

            print(f"\n[{i}/{len(rows)}] {name} target={target_parts}")
            print("VI keys:", list(vi_obj.keys()))
            vi_desc = get_vi_image_description(vi_obj)
            if isinstance(vi_desc, dict):
                print("VI desc keys:", list(vi_desc.keys()))
            else:
                print("VI desc type:", type(vi_desc))

            part_texts = {}
            skipped_empty_vi_source = []
            for part in target_parts:
                vi_text = extract_vi_part(vi_obj, part)

                if not vi_text and args.allow_impression_fallback:
                    vi_text = get_vi_impression(vi_obj)

                print(f"  {part}: len={len(vi_text)} text={vi_text[:180]}")

                if vi_text:
                    part_texts[part] = vi_text
                else:
                    skipped_empty_vi_source.append(part)

            if not part_texts:
                status = "skip_empty_vi_source:" + ",".join(skipped_empty_vi_source)
            elif args.dry_run:
                status = "dry_run_ok"
            else:
                backup_path = str(backup_file(src, backup_root, en_path))

                for part, vi_text in part_texts.items():
                    translated = translator.translate(vi_text)

                    # Safety: never overwrite a non-empty Vietnamese source with an empty English string.
                    if not normalize_text(translated):
                        raise RuntimeError(f"empty_translation_output:{name}:{part}")

                    en_desc[part] = translated
                    fixed_parts.append(part)

                save_json(en_path, en_obj)
                if skipped_empty_vi_source:
                    status = "fixed_partial_skip_empty_vi_source:" + ",".join(skipped_empty_vi_source)
                else:
                    status = "fixed"

        except Exception as e:
            status = "error"
            error = repr(e)
            print("[ERROR]", error)

        audit.append({
            "name": name,
            "reason": reason,
            "report_path": row.get("report_path", ""),
            "report_en_path": row.get("report_en_path", ""),
            "status": status,
            "fixed_parts": ",".join(fixed_parts),
            "backup_path": backup_path,
            "error": error,
        })

    if not args.dry_run:
        audit_csv.parent.mkdir(parents=True, exist_ok=True)
        with audit_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(audit[0].keys()))
            writer.writeheader()
            writer.writerows(audit)
        print("\nAudit saved:", audit_csv)

    summary = {}
    for r in audit:
        summary[r["status"]] = summary.get(r["status"], 0) + 1

    print("\nSummary:")
    for k, v in sorted(summary.items()):
        print(k, v)


if __name__ == "__main__":
    main()