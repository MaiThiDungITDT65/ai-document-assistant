# Bộ dữ liệu đánh giá truy xuất thông tin (DocuMind AI Benchmark)

## 1. Tổng quan bộ tài liệu mẫu (`data/sample_documents/`)
Toàn bộ 6 tài liệu đều là **tài liệu học thuật giả lập** của trường giả tưởng *Trường Đại học Kỹ thuật Minh Trí (MTTU)*, được tạo phục vụ mục đích minh họa và kiểm thử hệ thống RAG (không phải quy định chính thức của bất kỳ cơ sở đào tạo thực tế nào).

| Tệp tài liệu | Định dạng | Ngôn ngữ | Chủ đề chính |
|--------------|-----------|----------|--------------|
| `quy_dinh_thu_vien.pdf` | PDF (4 trang) | Tiếng Việt | Thẻ thư viện, giờ mở cửa, hạn mức mượn, gia hạn, phạt quá hạn, phòng nhóm, VPN |
| `quy_dinh_hoc_bong.docx` | DOCX | Tiếng Việt | Học bổng Khuyến khích, Tài năng NCKH, Vượt khó, hạn nộp, khiếu nại, chống trùng lặp |
| `huong_dan_dang_ky_hoc_phan.txt` | TXT (UTF-8) | Tiếng Việt | 3 đợt đăng ký, hạn mức tín chỉ, tiên quyết, sĩ số lớp, rút môn/điểm W, hạn học phí |
| `chuong_trinh_dao_tao_ai.pdf` | PDF (4 trang) | Tiếng Việt | Khung 132 tín chỉ AI, tiên quyết IT3102, 2 định hướng, GPU lab, thực tập, khóa luận |
| `hoat_dong_cau_lac_bo.docx` | DOCX | Tiếng Việt | Thành lập CLB, lịch sinh hoạt, hội phí, cộng điểm rèn luyện, tài trợ sự kiện, an toàn |
| `international_exchange_program.txt` | TXT (UTF-8) | Tiếng Anh | Điều kiện trao đổi quốc tế, IELTS/JLPT/TOPIK, hạn nộp, học bổng $1,500, bảo hiểm, chuyển tín chỉ |

## 2. Phương pháp chú thích bằng chứng (`evidence_annotations.json`)
- Có **55** đơn vị bằng chứng ổn định (`LIB_E01..LIB_E10`, `SCH_E01..SCH_E09`, `REG_E01..REG_E09`, `AI_E01..AI_E08`, `CLUB_E01..CLUB_E08`, `EXCH_E01..EXCH_E11`).
- Mỗi đơn vị bằng chứng lưu văn bản trích xuất nguyên văn (`evidence_text`), vị trí nguồn (`Trang X`, `Đoạn X`, `Dòng X–Y`) và `start_char`/`end_char` trong đoạn nguồn đã chuẩn hóa.
- Khi đánh giá các cấu hình chunking khác nhau (`64/16`, `96/24`, `110/25`, `120/30`), một chunk được coi là chứa bằng chứng chỉ khi thuộc đúng tài liệu/trang và chứa nguyên văn đoạn bằng chứng hoặc phủ phần lớn nội dung liên tiếp (`token_coverage >= 0.70`, `contiguous_char_ratio >= 0.55`).

## 3. Phân bố 60 câu hỏi & chính sách chia tách (`benchmark_questions.json`)
- **Tổng số câu hỏi**: 60 câu (Development: 20 câu — 17 trả lời được, 3 ngoài phạm vi; Held-out: 40 câu — 33 trả lời được, 7 ngoài phạm vi).
- **Phân bố theo nhóm**:
  - `direct_factual`: 18 (Dev: 6, Held-out: 12)
  - `paraphrased`: 14 (Dev: 5, Held-out: 9)
  - `cross_language`: 10 (Dev: 3, Held-out: 7)
  - `multi_evidence`: 8 (Dev: 3, Held-out: 5)
  - `out_of_scope`: 10 (Dev: 3, Held-out: 7)
- **Tách biệt Dev / Held-out**: Tập `dev` và `held_out` được thiết kế ưu tiên sử dụng các đơn vị bằng chứng tách biệt. Số đơn vị bằng chứng trùng giữa 2 tập: 1 (AI_E02).
- **Nguyên tắc đóng băng**: Toàn bộ câu hỏi, đáp án kỳ vọng và gán nhãn `split` được cố định trước khi chạy thực nghiệm; không dùng kết quả `held_out` để chọn hoặc tinh chỉnh siêu tham số.

## 4. Hạn chế của bộ benchmark
- Kích thước nhỏ (6 tài liệu, 60 câu hỏi) và mang tính giả lập tổng hợp (synthetic), không đại diện đầy đủ cho kho tài liệu thực tế quy mô lớn hoặc đa lĩnh vực.
- Kết quả Recall@k và MRR phản ánh hiệu quả truy xuất đoạn văn bản, **không phải** độ chính xác câu trả lời của mô hình sinh Gemini.
