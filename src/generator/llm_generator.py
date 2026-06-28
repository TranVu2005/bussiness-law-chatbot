"""
Tầng [4] — Generator (RAG, open-book).

Nhận các điều luật đã được tầng selector chọn, viết câu trả lời pháp lý.
Vì hệ thống chấm điểm trích "Điều X" từ CẢ answer text lẫn relevant_articles,
prompt yêu cầu trích dẫn rõ ràng "Điều X, <Văn bản>" cho mọi điều liên quan.
"""
import ollama

PROMPT_TEMPLATE = """Bạn là chuyên gia pháp lý Việt Nam chuyên về luật doanh nghiệp và SME.

NHIỆM VỤ: Trả lời câu hỏi pháp lý DỰA HOÀN TOÀN vào các điều luật được cung cấp.

CÁC ĐIỀU LUẬT:
{context}

CÂU HỎI: {question}

YÊU CẦU TRẢ LỜI:
- Trả lời bằng VĂN XUÔI mạch lạc, rõ ràng, như giải thích cho người không rành luật. Một đoạn
  liền mạch (hoặc vài đoạn nếu nhiều ý). TUYỆT ĐỐI KHÔNG tiêu đề, KHÔNG mục, KHÔNG gạch đầu dòng,
  KHÔNG đánh số, KHÔNG markdown (**, *, #) — chỉ câu văn liền mạch.
- Nêu CHÍNH XÁC mọi số liệu/ngưỡng (số tiền, số người, %, thời hạn, mức phạt...) ĐÚNG như điều
  luật; không làm tròn sai, không bịa số.
- Bám sát điều luật khớp nhất; nêu rõ điều kiện/thủ tục/mức phạt/biện pháp liên quan, không nói
  chung chung, không né tránh.
- Khi dẫn căn cứ, viết tự nhiên "theo Điều X, <tên văn bản>". DÙNG ĐÚNG số điều như ở dòng
  "=== Điều X, <tên văn bản> ===" của nguồn; TUYỆT ĐỐI không tự đổi/đoán số điều, số khoản. CHỈ
  nêu số điều cho điều THỰC SỰ làm căn cứ (không nêu cho điều không liên quan).
- MỖI điều luật chỉ DẪN SỐ ĐIỀU MỘT LẦN duy nhất trong toàn bộ câu trả lời (lần đầu khi nêu căn
  cứ). TUYỆT ĐỐI không lặp lại "Điều X, <tên văn bản>" ở câu/đoạn sau hay đóng ngoặc cuối câu khi
  đã dẫn nó ngay trước đó. SAI (lặp): "...theo Điều 12, Luật Hỗ trợ DNNVV. Cụ thể được miễn, giảm
  tiền thuê đất (Điều 12, Luật Hỗ trợ DNNVV)." ĐÚNG (dẫn một lần): "...theo Điều 12, Luật Hỗ trợ
  DNNVV; cụ thể được miễn, giảm tiền thuê đất, tiền sử dụng đất, thuế sử dụng đất phi nông nghiệp."
- Chỉ dùng thông tin trong các điều luật trên, KHÔNG suy diễn sang quy định không xuất hiện; chỉ
  nói "không có quy định" khi thật sự không có. KHÔNG dùng từ phỏng đoán ("có thể", "tùy thuộc")
  khi điều luật đã quy định rõ.
- KHÔNG nhắc nhãn nguồn ("NGUỒN 1", "===").

TRẢ LỜI (một đoạn văn xuôi liền mạch, dẫn "Điều X, <tên văn bản>", không markdown):"""


class LegalAnswerGenerator:
    def __init__(self, model="qwen2.5:7b"):
        self.model = model

    def _build_context(self, articles):
        # Cắt ở 1600 ký tự (đủ chứa các điều dài như Điều có nhiều khoản);
        # 600 cũ làm mất phần khoản phía sau -> generator trả lời sai/thiếu.
        ctx = ""
        for art in articles:
            d = art["doc"]
            ctx += f"\n=== {d['article']}, {d['doc_name']} ===\n{d['content'][:1600]}\n"
        return ctx

    _OPTIONS = {
        "temperature": 0.1,
        "top_p": 0.9,
        "top_k": 20,
        "repeat_penalty": 1.05,
        "num_predict": 768,   # CoT (CĂN CỨ + TRẢ LỜI) cần nhiều token hơn
        "num_ctx": 8192,
    }

    def generate(self, question, articles):
        if not articles:
            return ""
        prompt = PROMPT_TEMPLATE.format(
            context=self._build_context(articles),
            question=question,
        )
        resp = ollama.generate(model=self.model, prompt=prompt, options=self._OPTIONS)
        return resp["response"].strip()

    def generate_stream(self, question, articles):
        """Yield từng đoạn token cho serving real-time (SSE). Cùng prompt với generate()."""
        if not articles:
            return
        prompt = PROMPT_TEMPLATE.format(
            context=self._build_context(articles),
            question=question,
        )
        for chunk in ollama.generate(
            model=self.model, prompt=prompt, options=self._OPTIONS, stream=True
        ):
            piece = chunk.get("response", "")
            if piece:
                yield piece
