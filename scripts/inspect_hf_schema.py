"""
Soi schema các dataset HF qua datasets-server REST API (KHÔNG cần thư viện `datasets`,
chỉ cần internet). Mục đích: xem dataset có trường "tình trạng hiệu lực" không, để
quyết định cách lọc văn bản còn hiệu lực trước khi mở rộng corpus.

Chạy:
  python scripts/inspect_hf_schema.py
  python scripts/inspect_hf_schema.py --dataset th1nhng0/vietnamese-legal-documents
"""
import argparse
import collections
import io
import json
import sys
import urllib.request

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

API = "https://datasets-server.huggingface.co"
DATASETS = [
    "phamhoangf/vietnamese-legal-documents",
    "th1nhng0/vietnamese-legal-documents",
]
VALIDITY_HINTS = [
    "hiệu lực", "hieu luc", "tình trạng", "tinh trang", "status",
    "effect", "expire", "valid", "het hieu", "ngay co hieu", "ngay het",
]


def get(path):
    req = urllib.request.Request(API + path, headers={"User-Agent": "Mozilla/5.0"})
    return json.load(urllib.request.urlopen(req, timeout=45))


def configs_splits(ds):
    try:
        s = get(f"/splits?dataset={ds}")
        return [(x["config"], x["split"]) for x in s.get("splits", [])]
    except Exception:
        return [("default", "train")]


def sizes(ds):
    try:
        sz = get(f"/size?dataset={ds}").get("size", {}).get("configs", [])
        return {c["config"]: c.get("num_rows") for c in sz}
    except Exception:
        return {}


def maybe_json(v):
    if isinstance(v, str) and v.strip().startswith("{"):
        try:
            return json.loads(v)
        except Exception:
            return v
    return v


def inspect(ds):
    print("\n" + "=" * 70)
    print("DATASET:", ds)
    print("=" * 70)
    sz = sizes(ds)
    if sz:
        print("  Kích thước:", ", ".join(f"{k}={v:,}" for k, v in sz.items()))
    cs = configs_splits(ds)
    print("  configs/splits:", cs[:8])

    for cfg, split in cs:
        print(f"\n  --- config={cfg} split={split} ---")
        try:
            d = get(f"/first-rows?dataset={ds}&config={cfg}&split={split}")
        except Exception as e:
            print("    ERR:", str(e)[:160]); continue
        rows = d.get("rows", [])
        if not rows:
            continue
        # gộp key (mở dict lồng trong metadata nếu có)
        allk, validk = {}, {}
        statuses = collections.Counter()
        for row in rows:
            flat = {}
            for k, v in row["row"].items():
                v = maybe_json(v)
                if isinstance(v, dict):
                    for kk, vv in v.items():
                        flat[f"{k}.{kk}"] = vv
                else:
                    flat[k] = v
            for k, v in flat.items():
                s = str(v)
                allk.setdefault(k, (s[:90] + "…") if len(s) > 90 else s)
                if any(h in (k + " " + s[:120]).lower() for h in VALIDITY_HINTS):
                    validk[k] = allk[k]
                if "tinh_trang_hieu_luc" in k or "effect_status" in k:
                    statuses[s] += 1
        for k, ex in list(allk.items())[:25]:
            print(f"      {k:<26}: {ex}")
        if validk:
            print("    >> Trường liên quan hiệu lực:", list(validk.keys()))
        if statuses:
            print("    >> Giá trị tình trạng (mẫu):",
                  dict(statuses.most_common()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=None)
    args = ap.parse_args()
    for ds in ([args.dataset] if args.dataset else DATASETS):
        inspect(ds)


if __name__ == "__main__":
    main()
