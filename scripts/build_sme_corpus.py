"""
Dựng raw html+metadata CHỈ cho whitelist DN/SME, content lấy từ legacy/content (HF)
(full text, vá các stub rỗng), fallback html cũ non-stub. Sau đó chạy 01_parse.

Vì sao: corpus cũ thiếu/rỗng nhiều luật cốt lõi (data/content HF rỗng 11%); legacy/content
(tra theo doc_code) có full text. Whitelist + ghim luật nền ở scripts/sme_whitelist.py
-> outputs/sme_whitelist.csv. Loại các mã đã nằm scope_dropped (curation off-scope cũ).

Chạy:
  python scripts/sme_whitelist.py        # tạo CSV + cache legacy (chạy trước)
  python scripts/build_sme_corpus.py     # backup + ghi raw SME + (tự gọi 01_parse)
  python scripts/build_sme_corpus.py --no-parse   # chỉ ghi raw, không parse
"""
import argparse
import csv
import html as _html
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r"d:\GitHub\bussiness-law-chatbot")
HTML_DIR = ROOT / "corpus/raw/html"
META_DIR = ROOT / "corpus/raw/metadata"
WL_CSV = ROOT / "outputs/sme_whitelist.csv"
LEGACY_CACHE = ROOT / "scripts/.cache_legacy_bycode.pkl"
DROPPED = ROOT / "data/scope_dropped_codes.json"


def norm(c):
    return re.sub(r"\s+", "", (c or "")).upper()


def sanitize(code):
    s = (code or "").strip().replace("/", "-").replace(" ", "-")
    return re.sub(r'[\\:*?"<>|]+', "", s) or "novb"


def make_doc_name(loai, title):
    t = (title or "").strip()
    loai = (loai or "").strip()
    if not t:
        return loai
    if not loai or t.lower().startswith(loai.lower()):
        return t
    return f"{loai} {t[0].upper()}{t[1:]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-parse", action="store_true")
    args = ap.parse_args()
    t0 = time.time()

    rows = list(csv.DictReader(open(WL_CSV, encoding="utf-8-sig")))
    dropped = {norm(c) for c in json.load(open(DROPPED, encoding="utf-8"))}
    legacy = pickle.load(open(LEGACY_CACHE, "rb"))
    print(f"whitelist={len(rows)} | scope_dropped={len(dropped)} | legacy_codes={len(legacy)}")

    # index metadata cũ theo doc_code -> (stem, meta) để lấy html cũ + doc_name chuẩn
    old_by_code = {}
    for mf in META_DIR.glob("*.json"):
        try:
            m = json.loads(mf.read_text(encoding="utf-8"))
        except Exception:
            continue
        nc = norm(m.get("doc_code"))
        if nc and nc not in old_by_code:
            old_by_code[nc] = (mf.stem, m)

    # backup raw cũ
    ts = time.strftime("%Y%m%d_%H%M%S")
    for d in (HTML_DIR, META_DIR):
        bak = d.with_name(d.name + f"_bak_{ts}")
        shutil.move(str(d), str(bak))
        print(f"backup {d.name} -> {bak.name}")
    HTML_DIR.mkdir(parents=True)
    META_DIR.mkdir(parents=True)
    old_html_dir = HTML_DIR.with_name(f"html_bak_{ts}")

    n_leg = n_old = n_skip = 0
    skipped = []
    for r in rows:
        code = r["doc_code"].strip()
        nc = norm(code)
        if nc in dropped:          # tôn trọng curation off-scope cũ
            n_skip += 1
            skipped.append((code, "scope_dropped"))
            continue
        stem = sanitize(code)
        doc_type = r.get("doc_type", "")
        # doc_name: ưu tiên metadata cũ (đã chuẩn), else dựng từ title
        oldstem, oldmeta = old_by_code.get(nc, (None, {}))
        doc_name = oldmeta.get("doc_name") or make_doc_name(doc_type, r.get("title", ""))

        html = None
        if nc in legacy:
            body = _html.escape(legacy[nc])
            html = f"<html><body><pre>{body}</pre></body></html>"
            n_leg += 1
        elif oldstem:
            oldhtml = old_html_dir / f"{oldstem}.html"
            if oldhtml.exists() and oldhtml.stat().st_size > 1500:
                html = oldhtml.read_text(encoding="utf-8", errors="replace")
                n_old += 1
        if html is None:
            n_skip += 1
            skipped.append((code, "no-content"))
            continue

        (HTML_DIR / f"{stem}.html").write_text(html, encoding="utf-8", errors="replace")
        meta = {
            "doc_code": code, "doc_name": doc_name, "doc_type": doc_type,
            "domain": oldmeta.get("domain", ""), "status": r.get("status", ""),
            "issued": oldmeta.get("issued", ""),
        }
        (META_DIR / f"{stem}.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"\nĐã ghi raw SME: legacy={n_leg}, html_cũ={n_old}, bỏ={n_skip}")
    print(f"  (bỏ scope_dropped + no-content: {len(skipped)})")
    json.dump(skipped, open(ROOT / "outputs/sme_skipped.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    total = n_leg + n_old
    print(f"  tổng VB đưa vào parse: {total}")

    if args.no_parse:
        print("--no-parse: dừng. Chạy 01_parse khi sẵn sàng.")
        return
    print("\n=== chạy 01_parse_html_corpus.py ===")
    subprocess.run([sys.executable, "scripts/01_parse_html_corpus.py"], check=True, cwd=str(ROOT))
    print(f"=== XONG {time.time()-t0:.0f}s ===")


if __name__ == "__main__":
    main()
