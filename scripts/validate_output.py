"""
Validate format của results.json trước khi submit.
Chạy: python scripts/validate_output.py outputs/results.json
"""
import json
import re
import sys


def validate(path):
    results = json.load(open(path, encoding="utf-8"))
    errors = []

    for i, r in enumerate(results):
        for field in ["id", "question", "answer", "relevant_docs", "relevant_articles"]:
            if field not in r:
                errors.append(f"[{i}] Missing field: {field}")

        for art in r.get("relevant_articles", []):
            if art.count("|") != 2:
                errors.append(f"[{i}] Bad article format (cần code|name|Điều X): {art}")

        for doc in r.get("relevant_docs", []):
            if doc.count("|") != 1:
                errors.append(f"[{i}] Bad doc format (cần code|name): {doc}")

        if r.get("answer") and not re.search(r"Điều\s+\d+", r["answer"]):
            errors.append(f"[{i}] No citation in answer (thiếu 'Điều X')")

    total = len(results)
    if errors:
        print(f"FAIL — {len(errors)} errors in {total} results:")
        for e in errors[:20]:
            print(f"  {e}")
        if len(errors) > 20:
            print(f"  ... và {len(errors) - 20} lỗi khác")
    else:
        print(f"OK — {total} results hợp lệ, sẵn sàng submit!")

    return len(errors) == 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python scripts/validate_output.py <path/to/results.json>")
        sys.exit(1)
    ok = validate(sys.argv[1])
    sys.exit(0 if ok else 1)
