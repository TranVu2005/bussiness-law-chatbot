"""
Crawl HTML văn bản pháp luật từ vbpl.vn.

Chạy:
  python scripts/crawl_vbpl.py --limit 200        # crawl 200 văn bản ưu tiên nhất
  python scripts/crawl_vbpl.py --limit 200 --dry  # dry-run, không download
"""
import argparse
import json
import time
import re
import sys
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

TARGETS_CSV = Path("corpus/raw/crawl_targets.csv")
HTML_DIR    = Path("corpus/raw/html")
META_DIR    = Path("corpus/raw/metadata")
BASE_URL    = "https://vbpl.vn/TW/Pages/vbpq-van-ban-goc.aspx?ItemID={id}"
DELAY       = 1.5   # giây giữa các request (tôn trọng server)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; LegalResearchBot/1.0)",
    "Accept-Language": "vi-VN,vi;q=0.9",
}

HTML_DIR.mkdir(parents=True, exist_ok=True)
META_DIR.mkdir(parents=True, exist_ok=True)


def sanitize_filename(so_ky_hieu: str) -> str:
    name = so_ky_hieu.strip().replace("/", "-").replace(" ", "-")
    name = re.sub(r"[\\:*?\"<>|]", "", name)
    return name


def fetch_html(doc_id: int, session: requests.Session) -> str | None:
    url = BASE_URL.format(id=doc_id)
    try:
        resp = session.get(url, timeout=20, headers=HEADERS)
        if resp.status_code == 200 and len(resp.text) > 500:
            return resp.text
    except requests.RequestException as e:
        print(f"\n  [WARN] id={doc_id}: {e}")
    return None


def save_metadata(row: pd.Series, filename: str):
    meta = {
        "doc_id":    str(row["id"]),
        "doc_code":  row["so_ky_hieu"],
        "doc_name":  row["title"],
        "doc_type":  row["loai_van_ban"],
        "filename":  filename,
    }
    path = META_DIR / f"{filename}.json"
    if not path.exists():
        path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--dry", action="store_true", help="Dry-run: không download")
    args = parser.parse_args()

    targets = pd.read_csv(TARGETS_CSV, encoding="utf-8-sig")
    targets = targets.head(args.limit)
    print(f"Targets: {len(targets)} văn bản")

    if args.dry:
        print("\nDry-run mode — danh sách sẽ crawl:")
        for _, r in targets.iterrows():
            print(f"  [{r['id']}] {r['so_ky_hieu']} — {str(r['title'])[:55]}")
        return

    session = requests.Session()
    ok, skip, fail = 0, 0, 0

    for _, row in tqdm(targets.iterrows(), total=len(targets), desc="Crawling"):
        filename = sanitize_filename(str(row["so_ky_hieu"]))
        out_path = HTML_DIR / f"{filename}.html"

        if out_path.exists():
            skip += 1
            continue

        html = fetch_html(int(row["id"]), session)
        if html:
            out_path.write_text(html, encoding="utf-8", errors="replace")
            save_metadata(row, filename)
            ok += 1
        else:
            fail += 1

        time.sleep(DELAY)

    print(f"\n✓ Downloaded: {ok}  |  Skipped: {skip}  |  Failed: {fail}")
    print(f"Tổng HTML trong corpus/raw/html/: {len(list(HTML_DIR.glob('*.html')))}")
    print("\nBước tiếp theo:")
    print("  python scripts/01_parse_html_corpus.py")
    print("  python scripts/08_build_index.py")


if __name__ == "__main__":
    main()