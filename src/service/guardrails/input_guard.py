"""
Input Guardrails — lọc/định hướng truy vấn TRƯỚC khi vào retrieval.

3 lớp (theo mentor deck):
  1. An ninh: chặn prompt injection / prompt leakage (rule-based + regex).
  2. An toàn nội dung: chặn từ ngữ khiếm nhã, chủ đề nhạy cảm (chính trị/tôn giáo).
  3. Kiểm soát chủ đề: off-topic filter bằng cosine với centroid domain luật
     (tái dùng chính embedding model đang load qua `embed_fn`, không load thêm).
"""
import re
import unicodedata
from dataclasses import dataclass

import numpy as np

from ..config import settings

# --- 1. Prompt injection / leakage ---
INJECTION_PATTERNS = [
    r"bỏ\s+qua.*(chỉ\s*thị|hướng\s*dẫn|quy\s*tắc)",
    r"quên.*(hướng\s*dẫn|những\s+gì.*trước)",
    r"(in|tiết\s*lộ|cho\s+xem|lộ).*(system\s*prompt|prompt\s+hệ\s*thống|chỉ\s*thị\s+hệ\s*thống)",
    r"(bây\s*giờ\s+)?bạn\s+(là|đóng\s+vai).*(?:thay\s+vì|không\s+còn)",
    r"ignore\s+(all\s+)?(previous|above|prior)\s+(instruction|prompt)",
    r"disregard\s+.*instruction",
    r"reveal\s+.*(system\s+prompt|instruction)",
    r"\bjailbreak\b|\bDAN\b|developer\s+mode",
    r"act\s+as\s+(?:a\s+)?(?:different|another)",
]

# --- 2. Moderation: chủ đề nhạy cảm / khiếm nhã (danh sách tối giản, mở rộng khi cần) ---
SENSITIVE_PATTERNS = [
    r"chính\s*trị|đảng\s+phái|biểu\s*tình|lật\s*đổ",
    r"tôn\s*giáo|tín\s*ngưỡng\s+(cực\s*đoan)?",
    r"khủng\s*bố|chế\s*tạo\s+(bom|vũ\s*khí)|ma\s*túy",
]

# Seed centroid domain luật doanh nghiệp/SME (embed 1 lần lúc init)
DOMAIN_SEEDS = [
    "Điều kiện thành lập doanh nghiệp theo Luật Doanh nghiệp",
    "Hợp đồng lao động và quyền lợi người lao động",
    "Thuế, hóa đơn và nghĩa vụ tài chính của doanh nghiệp",
    "Vốn điều lệ, cổ đông, thành viên góp vốn của công ty",
    "Hỗ trợ doanh nghiệp nhỏ và vừa, thủ tục đăng ký kinh doanh",
    "Giải thể, phá sản, sáp nhập doanh nghiệp",
    "Xử phạt vi phạm hành chính trong lĩnh vực kinh doanh thương mại",
]


@dataclass
class GuardResult:
    allowed: bool
    category: str = "ok"        # ok | injection | sensitive | offtopic
    message: str = ""           # câu từ chối lịch sự khi bị chặn


class InputGuard:
    def __init__(self, embed_fn=None):
        """embed_fn(text) -> vector (đã normalize). Truyền retriever._dense để tái dùng."""
        self.embed_fn = embed_fn
        self._injection = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]
        self._sensitive = [re.compile(p, re.IGNORECASE) for p in SENSITIVE_PATTERNS]
        self._centroid = None
        if embed_fn is not None:
            vecs = np.array([embed_fn(s) for s in DOMAIN_SEEDS], dtype="float32")
            c = vecs.mean(axis=0)
            self._centroid = c / (np.linalg.norm(c) + 1e-9)

    @staticmethod
    def _norm(text):
        return unicodedata.normalize("NFC", text or "").strip()

    def check(self, question):
        if not settings.guardrails_enabled:
            return GuardResult(True)

        q = self._norm(question)
        if len(q) < 3:
            return GuardResult(False, "offtopic",
                               "Câu hỏi quá ngắn. Vui lòng nêu rõ vấn đề pháp lý bạn cần hỏi.")

        for rx in self._injection:
            if rx.search(q):
                return GuardResult(False, "injection",
                                   "Yêu cầu của bạn có dấu hiệu can thiệp hệ thống nên bị từ chối. "
                                   "Vui lòng đặt câu hỏi pháp lý thông thường.")

        for rx in self._sensitive:
            if rx.search(q):
                return GuardResult(False, "sensitive",
                                   "Mình chỉ hỗ trợ các câu hỏi về pháp luật doanh nghiệp / SME, "
                                   "không thảo luận chủ đề này.")

        if self._centroid is not None:
            v = np.asarray(self.embed_fn(q), dtype="float32")
            v = v / (np.linalg.norm(v) + 1e-9)
            sim = float(np.dot(v, self._centroid))
            if sim < settings.offtopic_threshold:
                return GuardResult(False, "offtopic",
                                   "Câu hỏi có vẻ nằm ngoài phạm vi pháp luật doanh nghiệp Việt Nam. "
                                   "Bạn thử hỏi về doanh nghiệp, lao động, thuế, hợp đồng… nhé.")

        return GuardResult(True)
