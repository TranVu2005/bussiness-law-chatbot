"""
Tầng [3] — LLM Selector (three-stage retrieval, tối ưu F2).

Nhận top-20 chunk từ cross-encoder, gộp về article-level (mỗi Điều một đại diện),
rồi để LLM chọn TẬP điều liên quan (ưu tiên recall, không bỏ sót cho câu cross-doc).
Có floor (luôn giữ top-K cross-encoder) + cap để cân bằng Precision cho F2.
"""
import re
import ollama

SELECT_PROMPT = """Cho câu hỏi pháp lý sau, hãy xác định TẤT CẢ điều luật liên quan để trả lời ĐẦY ĐỦ.

CÂU HỎI: {question}

CÁC ĐIỀU LUẬT:
{articles}

SUY LUẬN TỪNG BƯỚC (chain-of-thought, NGẮN GỌN):
1. Xác định các khía cạnh pháp lý câu hỏi cần (định nghĩa, điều kiện, thủ tục, chế tài, biện pháp khắc phục...).
2. Soát lần lượt từng điều [N]: ghi RẤT NGẮN điều đó đáp ứng khía cạnh nào, hoặc vì sao không liên quan.
3. Câu hỏi pháp lý thường cần nhiều điều từ nhiều văn bản → ưu tiên KHÔNG BỎ SÓT; chỉ loại điều hoàn toàn không liên quan.

Sau khi suy luận, kết thúc bằng ĐÚNG MỘT dòng cuối cùng theo định dạng (chỉ gồm các số [N] liên quan, cách nhau bởi dấu phẩy, mức độ liên quan giảm dần):
ĐÁP ÁN: 3, 1, 7, 5"""


class LLMSelector:
    def __init__(self, model="qwen2.5:7b", floor=3, cap=8, min_score=None):
        self.model = model
        self.floor = floor   # luôn giữ ít nhất top-N cross-encoder (sàn recall)
        self.cap = cap       # tối đa số điều trả về (giữ precision cho F2)
        # Ngưỡng rerank_score để CHẶN điều yếu khi padding tới cap (chống nhiễu
        # per-query). None = tắt (giữ hành vi cũ: pad đủ cap). Floor luôn được giữ
        # bất kể điểm để không bóp recall. Calibrate bằng phân bố điểm thực tế.
        self.min_score = min_score

    @staticmethod
    def _score_of(art):
        return art.get("rerank_score", art.get("score", 0.0))

    def _apply_cap(self, merged):
        """Cắt tới cap, NHƯNG khi min_score bật: chỉ độn điều có rerank_score đủ cao
        (giữ floor đầu danh sách vô điều kiện làm sàn recall)."""
        if self.min_score is None:
            return merged[: self.cap]
        out = []
        for i, art in enumerate(merged):
            if len(out) >= self.cap:
                break
            if i < self.floor or self._score_of(art) >= self.min_score:
                out.append(art)
        return out

    @staticmethod
    def dedup_articles(candidates):
        """Gộp các chunk về article-level: mỗi dieu_id giữ chunk điểm cao nhất."""
        best = {}
        order = []
        for c in candidates:
            key = c["doc"].get("dieu_id", c["doc"]["id"])
            if key not in best:
                best[key] = c
                order.append(key)
            else:
                prev = best[key]
                if c.get("rerank_score", c.get("score", 0)) > prev.get("rerank_score", prev.get("score", 0)):
                    best[key] = c
        return [best[k] for k in order]

    def _build_article_list(self, articles):
        lines = []
        for i, c in enumerate(articles, 1):
            d = c["doc"]
            title = f"{d['article']} — {d['doc_name']}"
            snippet = d["content"][:280].replace("\n", " ")
            lines.append(f"[{i}] {title}\n{snippet}")
        return "\n---\n".join(lines)

    def select(self, question, candidates):
        """
        Trả về danh sách điều liên quan (article-level dict), tối ưu F2.
        candidates: output cross-encoder (đã có rerank_score), có thể trùng dieu_id.
        """
        articles = self.dedup_articles(candidates)
        if not articles:
            return []

        # Sàn recall: luôn giữ top-floor cross-encoder
        floor_set = articles[:self.floor]

        if len(articles) <= self.floor:
            return floor_set

        prompt = SELECT_PROMPT.format(
            question=question,
            articles=self._build_article_list(articles),
        )

        try:
            resp = ollama.generate(
                model=self.model,
                prompt=prompt,
                # num_predict cao hơn để chứa suy luận CoT + dòng ĐÁP ÁN
                options={"temperature": 0.0, "num_predict": 384, "num_ctx": 6144},
            )
            raw = resp["response"].strip()
            # CHỈ parse số ở dòng "ĐÁP ÁN:" (không quét số trong phần suy luận CoT).
            ans = list(re.finditer(r"ĐÁP\s*ÁN\s*:?(.*)", raw, re.IGNORECASE))
            answer_part = ans[-1].group(1) if ans else (raw.splitlines() or [""])[-1]
            indices = [int(x) for x in re.findall(r"\d+", answer_part)
                       if 1 <= int(x) <= len(articles)]
        except Exception:
            indices = []

        # LLM-selected theo thứ tự, loại trùng
        seen = set()
        selected = []
        for idx in indices:
            art = articles[idx - 1]
            key = art["doc"].get("dieu_id", art["doc"]["id"])
            if key not in seen:
                seen.add(key)
                selected.append(art)

        # Union với floor (sàn recall) — floor đứng trước để không mất top cross-encoder
        merged = []
        merged_keys = set()
        for art in floor_set + selected:
            key = art["doc"].get("dieu_id", art["doc"]["id"])
            if key not in merged_keys:
                merged_keys.add(key)
                merged.append(art)

        return self._apply_cap(merged)
