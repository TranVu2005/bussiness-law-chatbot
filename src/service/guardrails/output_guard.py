"""
Output Guardrails — kiểm định phản hồi TRƯỚC khi trả cho người dùng.

  1. Grounding: answer rỗng / không có điều nào được chọn -> FALLBACK.
  2. Citation verification (chống ảo giác điều luật): mọi "Điều X" trong answer
     phải nằm trong tập điều đã được selector chọn; số điều lạ -> gắn cờ cảnh báo.
  3. Script filtering: loại ký tự ngoài hệ Latin/Việt (Qwen đôi khi rò CJK/Cyrillic).
  4. PII scrub: che email / số điện thoại / CCCD nếu lỡ xuất hiện.
"""
import re

FALLBACK_ANSWER = (
    "Không tìm thấy điều luật liên quan trong cơ sở dữ liệu. "
    "Vui lòng tham khảo trực tiếp văn bản pháp luật chính thức."
)

_DIEU_RX = re.compile(r"Điều\s+(\d+)")
_CJK_CYR_RX = re.compile(r"[　-鿿Ѐ-ӿ؀-ۿ]")
_EMAIL_RX = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_PHONE_RX = re.compile(r"(?<!\d)(0|\+84)(\d[\s.-]?){8,9}\d(?!\d)")
_CCCD_RX = re.compile(r"(?<!\d)\d{12}(?!\d)")


class OutputGuard:
    def _allowed_numbers(self, selected):
        nums = set()
        for art in selected:
            d = art.get("doc", art)
            an = d.get("article_number")
            if an:
                nums.add(str(an).strip())
            m = _DIEU_RX.search(d.get("article", "") or "")
            if m:
                nums.add(m.group(1))
        return nums

    def check(self, answer, selected):
        """Trả về (clean_answer, warnings: list[str])."""
        warnings = []

        if not answer or not answer.strip() or not selected:
            return FALLBACK_ANSWER, ["grounding: không có căn cứ -> trả lời fallback"]

        # 3. Script filtering
        if _CJK_CYR_RX.search(answer):
            answer = _CJK_CYR_RX.sub("", answer)
            warnings.append("script: đã loại ký tự ngoài hệ Latin/Việt")

        # 2. Citation verification
        allowed = self._allowed_numbers(selected)
        cited = set(_DIEU_RX.findall(answer))
        invalid = sorted(cited - allowed, key=int) if allowed else sorted(cited)
        if invalid:
            warnings.append(
                "citation: phát hiện trích dẫn không có trong nguồn -> "
                + ", ".join(f"Điều {n}" for n in invalid)
            )

        # 4. PII scrub
        before = answer
        answer = _EMAIL_RX.sub("[email đã ẩn]", answer)
        answer = _PHONE_RX.sub("[số điện thoại đã ẩn]", answer)
        answer = _CCCD_RX.sub("[số định danh đã ẩn]", answer)
        if answer != before:
            warnings.append("pii: đã che thông tin cá nhân trong câu trả lời")

        return answer.strip(), warnings
