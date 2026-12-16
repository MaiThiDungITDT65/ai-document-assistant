# DocuMind AI

Trợ lý hỏi đáp tài liệu thông minh ứng dụng Retrieval-Augmented Generation (RAG).

> **English Summary:** **DocuMind AI** is a Vietnamese-first Retrieval-Augmented Generation (RAG) document assistant built with Python 3.12, Sentence Transformers (`paraphrase-multilingual-MiniLM-L12-v2`, CPU), FAISS (`IndexFlatIP`), Google Gemini (`gemini-2.5-flash` via `google-genai`), and Streamlit. It processes PDF, DOCX, and TXT files with Vietnamese Unicode NFC normalization, tokenizer-aware chunking (`120` tokens / `30` overlap), verifiable `[S1]`–`[Sn]` source citations, bounded session history, and a full retrieval-only fallback when Gemini is unavailable. On an annotated synthetic held-out benchmark (`40` questions across `6` fictional academic documents, `33` answerable + `7` out-of-scope), semantic retrieval achieved **93.94% Recall@5** and **0.7753 MRR@5** (`+12.12` percentage points Recall@5 over a `TF-IDF` baseline at `81.82%`), with documented retrieval-stage out-of-scope limitations (`0%` rejection at cosine threshold `0.35`) transparently presented in the evaluation dashboard.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini-2.5%20Flash-1A73E8?logo=googlegemini&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-IndexFlatIP-005571)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-MiniLM--L12--v2-FFD21E?logo=huggingface&logoColor=black)
![Streamlit](https://img.shields.io/badge/Streamlit-1.68-FF4B4B?logo=streamlit&logoColor=white)

---

## Tech Stack — Công nghệ sử dụng

| Nhóm công nghệ | Công nghệ sử dụng |
| :--- | :--- |
| **Ngôn ngữ lập trình** | Python (`3.12`) |
| **AI tạo sinh (Generative AI)** | Gemini 2.5 Flash, Google Gen AI SDK (`google-genai`) |
| **Kiến trúc AI** | Retrieval-Augmented Generation (RAG) |
| **Mô hình Embedding** | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| **NLP & Embedding** | Sentence Transformers, Hugging Face |
| **Tìm kiếm Vector** | FAISS (`faiss-cpu`, `IndexFlatIP`), Cosine Similarity |
| **Xử lý tài liệu** | PyMuPDF (`pymupdf`), `python-docx` |
| **Đánh giá truy xuất** | Scikit-learn, TF-IDF, Recall@k, MRR |
| **Phân tích dữ liệu** | NumPy, Pandas |
| **Trực quan hóa** | Plotly |
| **Ứng dụng Web** | Streamlit |
| **Kiểm thử** | Pytest |

---

## Mục lục

1. [Giới thiệu dự án](#1-giới-thiệu-dự-án)
2. [Mục tiêu và bài toán](#2-mục-tiêu-và-bài-toán)
3. [Tính năng chính](#3-tính-năng-chính)
4. [Kiến trúc hệ thống](#4-kiến-trúc-hệ-thống)
5. [Quy trình xử lý tài liệu](#5-quy-trình-xử-lý-tài-liệu)
6. [Embedding và truy xuất ngữ nghĩa](#6-embedding-và-truy-xuất-ngữ-nghĩa)
7. [Sinh câu trả lời và trích dẫn nguồn](#7-sinh-câu-trả-lời-và-trích-dẫn-nguồn)
8. [Bộ tài liệu mẫu và benchmark](#8-bộ-tài-liệu-mẫu-và-benchmark)
9. [Phương pháp đánh giá](#9-phương-pháp-đánh-giá)
10. [Kết quả thực nghiệm](#10-kết-quả-thực-nghiệm)
11. [Hình ảnh giao diện](#11-hình-ảnh-giao-diện)
12. [Cấu trúc thư mục](#12-cấu-trúc-thư-mục)
13. [Hướng dẫn cài đặt](#13-hướng-dẫn-cài-đặt)
14. [Cấu hình Gemini API](#14-cấu-hình-gemini-api)
15. [Hướng dẫn sử dụng](#15-hướng-dẫn-sử-dụng)
16. [Hướng dẫn chạy đánh giá](#16-hướng-dẫn-chạy-đánh-giá)
17. [Hướng dẫn chạy kiểm thử](#17-hướng-dẫn-chạy-kiểm-thử)
18. [Bảo mật và quyền riêng tư](#18-bảo-mật-và-quyền-riêng-tư)
19. [Hạn chế và hướng phát triển](#19-hạn-chế-và-hướng-phát-triển)
20. [Thông tin tác giả](#20-thông-tin-tác-giả)

---

## 1. Giới thiệu dự án

**DocuMind AI** là ứng dụng web hỏi đáp tài liệu đa định dạng (`PDF`, `DOCX`, `TXT`) sử dụng kiến trúc **Retrieval-Augmented Generation (RAG)** tối ưu cho tiếng Việt và hỗ trợ truy xuất chéo ngôn ngữ Việt–Anh. Hệ thống kết hợp tìm kiếm ngữ nghĩa cục bộ trên CPU (Sentence Transformers + FAISS) với khả năng tổng hợp câu trả lời có trích dẫn nguồn bằng **Gemini 2.5 Flash**.

Dự án được thiết kế theo hướng **minh bạch, kiểm chứng được và thân thiện với môi trường học thuật**: mọi câu trả lời AI đều gắn mã tham chiếu nguồn `[S1]`, `[S2]`... kèm vị trí thực tế (trang PDF, đoạn DOCX, dòng TXT), đồng thời hệ thống tự động chuyển sang **Chế độ chỉ truy xuất (Retrieval-Only)** khi không cấu hình hoặc mất kết nối Gemini API.

---

## 2. Mục tiêu và bài toán

Sinh viên, giảng viên và người nghiên cứu thường phải tra cứu thông tin rải rác qua nhiều tài liệu quy chế, giáo trình hoặc hướng dẫn dưới nhiều định dạng khác nhau:

- Tìm kiếm từ khóa truyền thống dễ bỏ sót khi người dùng diễn đạt khác câu chữ gốc hoặc đặt câu hỏi bằng tiếng Việt cho tài liệu tiếng Anh.
- Đưa toàn bộ tài liệu dài vào mô hình ngôn ngữ lớn gây tốn token, chậm và khó kiểm soát nguồn gốc thông tin.
- Các hệ thống RAG thiếu kiểm tra trích dẫn dễ tạo cảm giác tin cậy giả tạo hoặc suy diễn ngoài tài liệu.

**DocuMind AI** giải quyết bài toán này bằng quy trình tách đoạn theo tokenizer thực tế của mô hình embedding, truy xuất vector chuẩn hóa trong RAM, kiểm tra tính hợp lệ của mã trích dẫn đầu ra và đánh giá định lượng tách biệt giữa tập **Development** và **Held-out**.

---

## 3. Tính năng chính

- **Xử lý tài liệu đa định dạng cục bộ:** Đọc `PDF` (`PyMuPDF`), `DOCX` (`python-docx`) và `TXT` (`UTF-8`), chuẩn hóa Unicode tiếng Việt `NFC`, phát hiện trùng lặp nội dung qua `SHA-256`, phát hiện file rỗng/lỗi, PDF đặt mật khẩu và PDF chỉ chứa ảnh (thông báo rõ yêu cầu OCR).
- **Chia đoạn nhận thức tokenizer (Tokenizer-Aware Chunking):** Đếm token trực tiếp bằng tokenizer của `paraphrase-multilingual-MiniLM-L12-v2`, tính cả special tokens để bảo đảm không chunk nào vượt giới hạn `128` token của mô hình.
- **Truy xuất ngữ nghĩa cục bộ với FAISS:** Tạo vector `384` chiều chuẩn hóa L2 trên CPU (`float32`), tìm kiếm với `FAISS IndexFlatIP`, hỗ trợ lọc theo tài liệu trước bước Top-k và tái lập chỉ mục nguyên tử (atomic rebuild) khi xóa tài liệu.
- **Sinh câu trả lời bám sát ngữ cảnh và kiểm tra trích dẫn:** Dùng `gemini-2.5-flash`, phân tách rõ chỉ dẫn hệ thống với dữ liệu tài liệu không tin cậy, xác thực mã nguồn `[S1]..[Sn]`, xử lý hai trường hợp thiếu bằng chứng (Case A: không có đoạn đạt ngưỡng — không gọi Gemini; Case B: đoạn truy xuất không đủ thông tin).
- **Hội thoại có ngữ cảnh giới hạn & Chế độ chỉ truy xuất:** Lưu lịch sử tối đa `4` lượt theo phiên làm việc, hỗ trợ câu hỏi nối tiếp, vô hiệu hóa bằng chứng cũ khi tài liệu bị xóa, và giữ nguyên kết quả truy xuất khi Gemini không khả dụng.
- **Giao diện Streamlit 4 trang tiếng Việt:** *Thư viện tài liệu*, *Hỏi đáp AI*, *Truy xuất ngữ nghĩa* và *Đánh giá hệ thống*.

---

## 4. Kiến trúc hệ thống

Sơ đồ dưới đây mô tả luồng nạp tài liệu (trên) và luồng hỏi đáp / truy xuất có nhánh fallback (dưới) đúng theo mã nguồn đã triển khai:

```mermaid
flowchart TD
    subgraph INGEST["1. Quy trình nạp và lập chỉ mục tài liệu (Cục bộ trong RAM)"]
        U["Tải lên tài liệu (PDF / DOCX / TXT)"] --> DL["DocumentLoader: trích xuất, chuẩn hóa NFC, SHA-256"]
        DL --> TS["TokenizerTextSplitter (120 token / overlap 30, <= 126 content token)"]
        TS --> ES1["EmbeddingService: MiniLM-L12-v2 trên CPU (384 chiều, L2)"]
        ES1 --> VS["FaissVectorStore (IndexFlatIP cô lập theo phiên)"]
    end

    subgraph QUERY["2. Quy trình hỏi đáp RAG & Fallback"]
        Q["Câu hỏi người dùng (có ngữ cảnh câu hỏi trước nếu nối tiếp)"] --> ES2["EmbeddingService: Query Embedding"]
        ES2 --> RET["SemanticRetriever: FAISS Top-k=5 + Lọc ngưỡng (>= 0.35)"]
        RET --> CHK{"Có đoạn đạt ngưỡng?"}
        CHK -- "Không (Case A)" --> NOEV["Trả về thông báo thiếu bằng chứng (Không gọi Gemini)"]
        CHK -- "Có" --> CTX["Lắp ráp ngữ cảnh có giới hạn [S1..Sn] & lịch sử <= 4 lượt"]
        CTX --> MODE{"Bật Gemini & API khả dụng?"}
        MODE -- "Không / Lỗi API" --> RONLY["Chế độ chỉ truy xuất: hiển thị đoạn văn + metadata nguồn"]
        MODE -- "Có" --> LLM["Gemini 2.5 Flash (Bounded output & timeout)"]
        LLM --> CIT["Kiểm tra tính hợp lệ trích dẫn [S1..Sn] & thiếu bằng chứng (Case B)"]
        CIT --> ANS["Câu trả lời + Thẻ bằng chứng nguồn + Trạng thái kiểm định"]
    end

    VS -. "Vector & Metadata nguồn" .-> RET
```

---

## 5. Quy trình xử lý tài liệu

1. **Kiểm tra đầu vào & trích xuất (`src/document_loader.py`):**
   - Kiểm tra phần mở rộng hợp lệ (`.pdf`, `.docx`, `.txt`), giới hạn dung lượng mặc định `20 MB/file` và tối đa `25` tài liệu/phiên.
   - Tính mã băm `SHA-256` từ byte nội dung để chặn tải trùng lặp cùng tài liệu.
   - Với PDF: dùng `import pymupdf` đọc từng trang, từ chối file đặt mật khẩu, phát hiện PDF chỉ chứa ảnh (`image-only`) và thông báo rõ ràng rằng hệ thống chưa tích hợp OCR.
   - Với DOCX & TXT: bảo toàn cấu trúc đoạn (`Đoạn N`) hoặc dòng (`Dòng A–B`), không tự bịa số trang cho DOCX/TXT.
   - Chuẩn hóa toàn bộ văn bản sang Unicode `NFC` và chuẩn hóa khoảng trắng để giữ nguyên dấu tiếng Việt.
2. **Tách đoạn theo tokenizer (`src/text_splitter.py`):**
   - Mô hình MiniLM đã xác minh có `max_seq_length = 128` (gồm `2` special tokens, nên giới hạn nội dung hiệu dụng là `126` token).
   - Cấu hình được chọn từ tập Development là **`chunk_size = 120` tokens**, **`chunk_overlap = 30` tokens**.
   - Mỗi chunk đều được kiểm tra độ dài token thực tế trước khi đưa vào embedding để tránh cắt cụt ngầm (silent truncation) và lưu kèm `chunk_id` ổn định.

---

## 6. Embedding và truy xuất ngữ nghĩa

- **Dịch vụ Embedding (`src/embeddings.py`):** Tải một lần và tái sử dụng mô hình `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` trên `cpu`, sinh mảng NumPy `float32` liên tục trong bộ nhớ (`contiguous`), chuẩn hóa vector `L2` (`384` chiều, `batch_size = 32`). Mặc định đọc từ cache cục bộ (`local_files_only=True`) để không phụ thuộc mạng khi chạy ứng dụng.
- **Vector Store (`src/vector_store.py`):** Sử dụng `FAISS IndexFlatIP` trên các vector đã chuẩn hóa L2 (tích vô hướng tương đương cosine similarity). Khi xóa tài liệu, chỉ mục được tái lập nguyên tử (atomic rebuild) nhằm giữ đồng bộ tuyệt đối giữa số vector và metadata nguồn; mỗi phiên người dùng giữ một `FaissVectorStore` độc lập trong RAM.
- **Semantic Retriever (`src/retriever.py`):** Hỗ trợ lọc theo danh sách `doc_ids` **trước** bước cắt Top-k (`default_top_k = 5`, `similarity_threshold = 0.35`), đo độ trễ truy xuất và trả về `RetrievedChunk` đầy đủ metadata.
  > **Lưu ý:** Điểm tương đồng cosine phản ánh mức độ gần gũi ngữ nghĩa bề mặt trong không gian vector, **không phải** độ tin cậy câu trả lời hay xác suất đúng sự thật.

---

## 7. Sinh câu trả lời và trích dẫn nguồn

- **Gemini Client (`src/llm_client.py`):** Sử dụng SDK chính thức `google-genai`, thiết lập timeout HTTP theo mili-giây, giới hạn `max_output_tokens = 1024`, chỉ retry giới hạn với lỗi tạm thời (không retry lỗi API key sai), và không bao giờ in/lộ `GEMINI_API_KEY` trong log hay thông báo lỗi.
- **RAG Pipeline (`src/rag_pipeline.py`):**
  - Gắn mã nguồn xác định `[S1]`, `[S2]`, ... cho từng đoạn văn bản được đưa vào context (`max_context_chunks = 5`, `max_context_chars = 6000`).
  - Prompt hệ thống tách biệt rõ phần **chỉ dẫn tin cậy** với phần **dữ liệu tài liệu không tin cậy** (`<<<DOCUMENT_EVIDENCE_START>>> ... <<<DOCUMENT_EVIDENCE_END>>>`) nhằm giảm thiểu rủi ro prompt injection trong nội dung tài liệu tải lên.
  - **Kiểm tra trích dẫn (Citation Validation):** Trích xuất toàn bộ mã `[S...]` trong câu trả lời Gemini và đối chiếu với ánh xạ nguồn thực tế, phân loại rõ: `valid`, `invalid_citations` (chứa mã nguồn không tồn tại), `missing_citations`, hoặc `insufficient_evidence`. *Lưu ý: mã trích dẫn hợp lệ về mặt cấu trúc không tự động chứng minh phát biểu đó đúng hoàn toàn về ngữ nghĩa.*
  - **Lịch sử hội thoại & Fallback:** Giữ tối đa `4` lượt hội thoại; kết hợp ngắn gọn câu hỏi trước khi xử lý câu hỏi nối tiếp; chuyển ngay sang **Chế độ chỉ truy xuất** kèm toàn bộ đoạn liên quan nếu API lỗi hoặc tắt Gemini.

---

## 8. Bộ tài liệu mẫu và benchmark

Hệ thống đi kèm bộ dữ liệu học thuật giả lập (**Trường Đại học Kỹ thuật Minh Trí — MTTU**) tại `data/sample_documents/` với nhãn minh họa rõ ràng (không đại diện cho quy chế chính thức của bất kỳ trường thực tế nào):

| Tên tệp | Định dạng | Ngôn ngữ | Nội dung chính |
|---|---|---|---|
| `quy_dinh_thu_vien.pdf` | PDF | Tiếng Việt | Hạn mức mượn sách, thời hạn, gia hạn, phạt quá hạn và phòng học nhóm |
| `quy_dinh_hoc_bong.docx` | DOCX | Tiếng Việt | Học bổng Khuyến khích học tập, điều kiện GPA/đạo đức, mức cấp và hạn nộp |
| `huong_dan_dang_ky_hoc_phan.txt` | TXT | Tiếng Việt | Các đợt đăng ký, giới hạn tín chỉ, rút học phần và quy tắc hoàn học phí |
| `chuong_trinh_dao_tao_ai.pdf` | PDF | Tiếng Việt | Khung chương trình `132` tín chỉ ngành AI, điều kiện tiên quyết và khóa luận |
| `hoat_dong_cau_lac_bo.docx` | DOCX | Tiếng Việt | Quy định CLB sinh viên, CLB Robotics, số CLB tối đa và điểm rèn luyện |
| `international_exchange_program.txt` | TXT | Tiếng Anh | Chương trình trao đổi quốc tế, yêu cầu tiếng Anh (`IELTS >= 6.5`), GPA & hồ sơ |

- **Chú thích bằng chứng (`data/evaluation/evidence_annotations.json`):** `55` đơn vị bằng chứng ổn định (`LIB_E*`, `SCH_E*`, `REG_E*`, `AI_E*`, `CLUB_E*`, `EXCH_E*`) gắn với vị trí thực tế và văn bản gốc, độc lập với cách chia chunk.
- **Bộ câu hỏi benchmark (`data/evaluation/benchmark_questions.json`):** Tổng **`60` câu hỏi** được đóng băng trước thử nghiệm, chia thành:
  - **Tập Development (`20` câu):** `17` câu trả lời được + `3` câu ngoài phạm vi (dùng duy nhất để so sánh cấu hình & chọn tham số).
  - **Tập Held-out (`40` câu):** `33` câu trả lời được + `7` câu ngoài phạm vi (dùng để đánh giá độc lập cuối cùng).
  - **Phân bố `5` nhóm câu hỏi (`60` câu):** `18` `direct_factual`, `14` `paraphrased`, `10` `cross_language`, `8` `multi_evidence`, `10` `out_of_scope`.

---

## 9. Phương pháp đánh giá

- **Độ đo chất lượng xếp hạng (Evidence-level):**
  - `Recall@k` (`k = 1, 3, 5`): Số bằng chứng gốc duy nhất (đã khử trùng lặp `evidence_id`) tìm được trong `k` chunk đầu chia cho tổng số bằng chứng cần thiết của câu hỏi, tính trung bình macro trên các câu trả lời được (hỗ trợ điểm thành phần với câu hỏi `multi_evidence`).
  - `MRR@5`: Trung bình nghịch đảo thứ hạng của chunk đầu tiên chứa bằng chứng hợp lệ trong Top-5 (`0` nếu không xuất hiện).
  - `Hit Rate@k`: Tỷ lệ câu hỏi tìm được ít nhất 1 bằng chứng hợp lệ trong Top-k (phân biệt rõ với `Recall@k`).
- **Độ đo hiệu năng & lọc ngưỡng:** Làm ấm mô hình (`warm-up`) trước khi đo, tách riêng `query_embed_latency_ms` (1 lần không cache cho mỗi câu hỏi) và `search_latency_ms`; đánh giá riêng tập `out_of_scope` qua `OOS Rejection Rate` và `Answerable Acceptance Rate` tại `4` ngưỡng (`0.25`, `0.35`, `0.45`, `0.55`).
- **Baseline từ khóa (`TF-IDF`):** `TfidfLexicalRetriever` dùng character n-gram (`3–5`, Unicode) trên đúng tập chunk, đúng cặp câu hỏi và đúng định nghĩa metric để so sánh công bằng.
- **Quy tắc chọn cấu hình trên Development:** Ưu tiên lần lượt `Recall@5`, `MRR@5`, cân bằng chấp nhận/từ chối ngoài phạm vi, và ưu tiên cấu hình ít chunk / độ trễ thấp hơn khi đồng hạng. **Không** tối ưu ngược lại dựa trên tập Held-out.

---

## 10. Kết quả thực nghiệm

> **Phạm vi dữ liệu thực nghiệm:** Các số liệu dưới đây được trích nguyên trạng từ `outputs/evaluation_summary.json`, `outputs/configuration_comparison.csv`, `outputs/category_metrics.csv` và `outputs/threshold_analysis.csv` trên **bộ benchmark giả lập, tổng hợp quy mô nhỏ (`6` tài liệu, `60` câu hỏi)**.

### A. So sánh 4 cấu hình chia đoạn trên tập Development (`17` câu trả lời được)

| Cấu hình | Chunk / Overlap | Số chunks | Max tokens | Semantic Recall@1 | Semantic Recall@3 | Semantic Recall@5 | Semantic MRR@5 | Độ trễ TB (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Config A | 64 / 16 | 114 | 66 | 0.2941 | 0.7647 | 0.8824 | 0.5461 | 23.03 |
| Config B | 96 / 24 | 73 | 97 | 0.5588 | 0.9118 | 0.9118 | 0.7451 | 23.01 |
| Config C | 110 / 25 | 67 | 112 | 0.6765 | 0.9118 | 0.9118 | 0.8039 | 23.00 |
| **Config D (Được chọn)** | **120 / 30** | **64** | **122** | **0.6765** | **0.9118** | **0.9118** | **0.8039** | **23.00** |

`Config D` đạt điểm cao nhất trên Development cùng `Config C`, nhưng gọn hơn (`64` so với `67` chunk) và đều nằm dưới giới hạn `128` token của MiniLM (`max_chunk_tokens = 122`). Cấu hình `Config D` và ngưỡng `0.35` được đóng băng trước khi đánh giá tập Held-out.

### B. Kết quả trên tập Held-out (`33` câu trả lời được, `64` chunks)

| Phương pháp truy xuất | Recall@1 | Recall@3 | Recall@5 | Hit Rate@5 | MRR@5 | Độ trễ TB (ms) | Trung vị độ trễ (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Semantic (MiniLM + FAISS)** | 0.6364 | **0.9091** | **0.9394** | **0.9697** | **0.7753** | 22.63 | 22.40 |
| **Lexical Baseline (`TF-IDF` char 3–5)** | **0.6667** | 0.7576 | 0.8182 | 0.8182 | 0.7409 | **0.90** | **0.87** |

- Truy xuất ngữ nghĩa đạt **Recall@5 = 93.94%**, cải thiện khoảng **+12.12 điểm phần trăm** so với baseline `TF-IDF` (`81.82%`) và nhỉnh hơn về `MRR@5` (`0.7753` so với `0.7409`).
- Ngược lại, `TF-IDF` có **độ trễ thấp hơn rõ rệt** (`0.90 ms` so với `22.63 ms`) và đạt **Recall@1 cao hơn** ở các câu hỏi trùng từ khóa trực tiếp.

### C. Phân tích theo nhóm câu hỏi trên tập Held-out

| Nhóm câu hỏi (`Held-out`) | Số câu | Semantic Recall@5 | TF-IDF Recall@5 | Semantic MRR@5 | TF-IDF MRR@5 | Ghi nhận chính |
|---|---:|---:|---:|---:|---:|---|
| `direct_factual` | 12 | 0.9167 | **1.0000** | 0.8194 | **0.9333** | TF-IDF vượt trội khi khớp nguyên văn từ khóa |
| `paraphrased` | 9 | **1.0000** | **1.0000** | 0.6389 | **0.8056** | Cả hai đạt 100% ở Top-5; TF-IDF xếp hạng đầu tốt hơn |
| `cross_language` | 7 | **1.0000** | 0.2857 | **0.8095** | 0.2857 | Lợi thế lớn nhất của MiniLM đa ngôn ngữ (`100%` vs `28.57%`) |
| `multi_evidence` | 5 | 0.8000 | 0.8000 | **0.8667** | 0.8000 | Cần cải thiện thu thập đủ mọi mảnh bằng chứng |

### D. Phân tích ngưỡng & Hạn chế nhận diện câu hỏi ngoài phạm vi (Out-of-Scope)

| Ngưỡng Cosine (`Held-out`) | Chấp nhận câu trả lời được (`33` câu) | Từ chối sai câu trả lời được | Từ chối câu ngoài phạm vi (`7` câu) | Chấp nhận nhầm câu ngoài phạm vi | Operational Recall@5 |
|---:|---:|---:|---:|---:|---:|
| `0.25` | 100.00% | 0.00% | 0.00% | 100.00% | 0.9394 |
| **`0.35` (Đã chọn)** | **100.00%** | **0.00%** | **0.00%** | **100.00%** | **0.9394** |
| `0.45` | 100.00% | 0.00% | 14.29% | 85.71% | 0.9394 |
| `0.55` | 100.00% | 0.00% | 28.57% | 71.43% | 0.8788 |

> **Hạn chế quan trọng của tầng truy xuất:** Tại ngưỡng **`0.35`**, **không có câu hỏi ngoài phạm vi nào trong `7` câu Held-out (`0%`) bị tầng truy xuất loại bỏ**, vì các câu hỏi ngoài phạm vi được thiết kế chứa từ vựng gần miền học thuật (học phí, chuyển ngành, thư viện...). Tăng ngưỡng lên `0.55` cũng chỉ từ chối được `28.57%` (`2/7`) mà đã làm tụt `Operational Recall@5` từ `0.9394` xuống `0.8788`.
>
> **Phân biệt tầng truy xuất và tầng sinh câu trả lời Gemini:** Kết quả `0%` ở bảng trên phản ánh giới hạn của bước lọc cosine đơn lẻ ở tầng truy xuất, **không** đo trực tiếp khả năng nhận biết thiếu bằng chứng của Gemini. Trong các lần kiểm thử tích hợp thực tế với Gemini API (tổng cộng `9` lượt gọi smoke test qua các giai đoạn triển khai — không phải benchmark sinh câu trả lời toàn diện), với câu hỏi ngoài phạm vi gần miền `Q57` (*"chuyển ngành từ Kỹ thuật Cơ khí sang ngành Trí tuệ nhân tạo"*), dù chunk từ `chuong_trinh_dao_tao_ai.pdf` đạt cosine `0.6903`, Gemini đã thừa nhận tài liệu không nêu quy định chuyển ngành (`insufficient_evidence=True`). Tuy nhiên, đây chỉ là một ví dụ quan sát được, không bảo đảm mọi câu hỏi ngoài phạm vi đều được xử lý đúng.

### E. Một số trường hợp truy xuất thất bại / chưa đầy đủ tiêu biểu (`Held-out`)

| Mã câu | Nhóm | Kết quả | Nguyên nhân quan sát được |
|---|---|---|---:|
| `Q25` | `direct_factual` | `Recall@5 = 0.0` | Nội dung quyền lợi học bổng Xuất sắc (`SCH_E04`) bị chia ranh giới qua `c0003`/`c0004` (`Đoạn 6`), khiến mỗi mảnh chunk không đáp ứng đủ ngưỡng khớp bằng chứng trong Top-5 |
| `Q51` | `multi_evidence` | `Recall@5 = 0.5` | Truy vấn về CLB Robotics khớp được `CLUB_E03`, nhưng các vị trí Top-5 còn lại bị các đoạn có từ khóa "AI / Robotics" từ `chuong_trinh_dao_tao_ai.pdf` chiếm chỗ trước `CLUB_E04` |
| `Q52` | `multi_evidence` | `Recall@5 = 0.5` | Câu hỏi tiếng Việt nhắm vào `international_exchange_program.txt` tìm được `EXCH_E02` ở hạng 1, nhưng đoạn `EXCH_E06` về hồ sơ giấy tờ bị đẩy ra ngoài Top-5 |

---

## 11. Hình ảnh giao diện

| Thư viện tài liệu | Hỏi đáp AI |
|---|---|
| ![Thư viện tài liệu](assets/screenshots/document_library.png) | ![Hỏi đáp AI](assets/screenshots/ai_chat.png) |
| *Quản lý tài liệu tải lên, nạp 6 tài liệu mẫu MTTU và lập chỉ mục 64 đoạn văn bản.* | *Hỏi đáp đa bằng chứng, câu hỏi nối tiếp kèm thẻ nguồn `[S1]`, `[S2]` và trạng thái kiểm định trích dẫn.* |

| Truy xuất ngữ nghĩa | Đánh giá hệ thống |
|---|---|
| ![Truy xuất ngữ nghĩa](assets/screenshots/retrieval_explorer.png) | ![Đánh giá hệ thống](assets/screenshots/system_evaluation.png) |
| *Trực quan hóa điểm cosine theo Top-k, đường ngưỡng và trình duyệt nội dung từng chunk.* | *Dashboard đối chiếu Config A–D, Semantic vs TF-IDF, hiệu năng theo nhóm và hạn chế ngưỡng `0.35`.* |

---

## 12. Cấu trúc thư mục

```text
ai-document-assistant/
├── app.py                              # Điểm khởi chạy chính của ứng dụng Streamlit
├── evaluate.py                         # Script chạy toàn bộ thực nghiệm benchmark
├── pytest.ini                          # Cấu hình pytest
├── requirements.txt                    # Danh sách thư viện chính
├── requirements-lock.txt               # Danh sách phiên bản khóa cho môi trường tái lập
├── .env.example                        # Mẫu biến môi trường (chỉ chứa placeholder)
├── .gitignore                          # Quy tắc loại trừ secret, cache và tài liệu nội bộ
├── .streamlit/
│   └── config.toml                     # Giao diện trắng / xanh navy & cấu hình server
├── app_pages/
│   ├── document_library.py             # Trang 1: Thư viện tài liệu
│   ├── ai_chat.py                      # Trang 2: Hỏi đáp AI
│   ├── retrieval_explorer.py           # Trang 3: Truy xuất ngữ nghĩa
│   └── system_evaluation.py            # Trang 4: Đánh giá hệ thống
├── src/
│   ├── config.py                       # Cấu hình dataclass tập trung & nạp .env an toàn
│   ├── models.py                       # Các immutable dataclass (Document, Chunk, RAGResponse...)
│   ├── document_loader.py              # Đọc PDF/DOCX/TXT, chuẩn hóa NFC, SHA-256
│   ├── text_splitter.py                # Chia đoạn theo tokenizer MiniLM
│   ├── embeddings.py                   # Dịch vụ MiniLM cục bộ trên CPU
│   ├── vector_store.py                 # Chỉ mục FAISS IndexFlatIP và tái lập nguyên tử
│   ├── retriever.py                    # Truy xuất ngữ nghĩa, lọc tài liệu & ngưỡng
│   ├── llm_client.py                   # Client Gemini API qua google-genai
│   ├── rag_pipeline.py                 # Điều phối RAG, prompt grounding, kiểm tra trích dẫn
│   ├── evaluation.py                   # Tính Recall@k, MRR, TF-IDF baseline & vẽ Plotly
│   └── ui/
│       ├── state.py                    # Quản lý st.session_state cô lập theo phiên
│       ├── components.py               # Sidebar, huy hiệu trạng thái & thẻ trích dẫn nguồn
│       └── evaluation_loader.py        # Nạp CSV/JSON đánh giá & biểu đồ cho UI
├── scripts/
│   ├── setup_embedding_model.py        # Tải trước & xác minh mô hình embedding cho máy mới
│   ├── generate_sample_documents.py    # Tái tạo 6 tài liệu giả lập MTTU
│   └── build_benchmark_data.py         # Xây dựng chú thích bằng chứng & 60 câu benchmark
├── data/
│   ├── sample_documents/               # 6 tài liệu học thuật giả lập (.pdf, .docx, .txt)
│   └── evaluation/                     # benchmark_questions.json, evidence_annotations.json, README.md
├── outputs/                            # Kết quả CSV/JSON thực nghiệm & 6 biểu đồ Plotly HTML
├── assets/screenshots/                 # 4 ảnh chụp màn hình ứng dụng (2560x1330 px)
└── tests/                              # Bộ kiểm thử tự động (unit, integration & Streamlit AppTest)
```

---

## 13. Hướng dẫn cài đặt

Yêu cầu hệ thống: **Windows 10/11 (64-bit)**, **Python 3.12**, tối thiểu ~2 GB dung lượng trống cho môi trường ảo và trọng số mô hình embedding.

### Bước 1: Clone mã nguồn và tạo môi trường ảo Python 3.12

```powershell
git clone https://github.com/MaiThiDungITDT65/ai-document-assistant.git
cd ai-document-assistant
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Bước 2: Cài đặt thư viện phụ thuộc

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Hoặc cài đúng bộ phiên bản đã kiểm chứng trên Windows CPU bằng `requirements-lock.txt`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

> **Lưu ý khi cài đặt:** Trên Windows, gói `torch==2.15.0` từ PyPI sử dụng bản CPU. Nếu cài `requirements-lock.txt` trên Linux và muốn dùng bản PyTorch chỉ chạy CPU để giảm dung lượng, hãy cài `torch` trước từ chỉ mục CPU (`--index-url https://download.pytorch.org/whl/cpu`) rồi mới cài phần còn lại.

### Bước 3: Tải một lần mô hình embedding cục bộ

Vì `EmbeddingService` mặc định chạy với `local_files_only=True` để không gọi mạng ngoài ý muốn khi ứng dụng đang hoạt động, người dùng cài mới cần chạy script khởi tạo một lần để tải `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` về cache HuggingFace:

```powershell
.\.venv\Scripts\python.exe scripts\setup_embedding_model.py
```

> **Xử lý sự cố tải HuggingFace trên Windows:** Script `setup_embedding_model.py` đã tự động đặt `HF_HUB_DISABLE_XET=1`. Nếu bạn tự tải mô hình từ script khác và gặp lỗi đứng tiến trình ở `0%` (`.incomplete`), hãy chạy `$env:HF_HUB_DISABLE_XET="1"` trong PowerShell trước khi thực thi.

---

## 14. Cấu hình Gemini API

Gemini API key là **tùy chọn**. Nếu chưa có API key, ứng dụng vẫn khởi chạy đầy đủ ở **Chế độ chỉ truy xuất (Retrieval-Only)**, trang *Truy xuất ngữ nghĩa* và trang *Đánh giá hệ thống*.

Để bật tính năng sinh câu trả lời ở trang *Hỏi đáp AI*:

```powershell
Copy-Item .env.example .env
```

Mở `.env` và điền thông số cá nhân (tuyệt đối không commit tệp `.env`):

```env
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash
```

---

## 15. Hướng dẫn sử dụng

Khởi chạy ứng dụng Streamlit bằng PowerShell:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Trình duyệt sẽ mở tại `http://localhost:8501` với 4 trang:

1. **Thư viện tài liệu:** Tải lên file `.pdf`, `.docx`, `.txt` hoặc bấm **Tải bộ tài liệu mẫu** (6 tài liệu giả lập MTTU), sau đó bấm **Lập chỉ mục tài liệu** để tạo embedding và chỉ mục FAISS.
2. **Hỏi đáp AI:** Đặt câu hỏi bằng tiếng Việt hoặc tiếng Anh, chọn câu hỏi gợi ý, kiểm tra thẻ nguồn trích dẫn `[S1]`, `[S2]` và trạng thái kiểm định. Có thể tắt tùy chọn Gemini ngay trên giao diện để chuyển sang **Chế độ chỉ truy xuất**.
3. **Truy xuất ngữ nghĩa:** Thử nghiệm thay đổi `Top-k` và `Ngưỡng tương đồng`, lọc theo tài liệu, xem biểu đồ điểm cosine và kiểm tra từng đoạn chunk cùng số token thực tế. (Các thay đổi trên trang này chỉ áp dụng cho truy vấn tương tác, không làm thay đổi kết quả benchmark đã đóng băng).
4. **Đánh giá hệ thống:** Xem trực tiếp các bảng số liệu Development vs Held-out, so sánh Semantic và TF-IDF, phân tích ngưỡng và các biểu đồ từ thư mục `outputs/`.

---

## 16. Hướng dẫn chạy đánh giá

Chạy lại toàn bộ thực nghiệm truy xuất trên tập Development (`20` câu) và Held-out (`40` câu) mà không cần Gemini API key:

```powershell
.\.venv\Scripts\python.exe evaluate.py
```

Kết quả được ghi ra:
- `outputs/evaluation_summary.json`
- `outputs/selected_config.json`
- `outputs/evaluation_results.csv`
- `outputs/configuration_comparison.csv`
- `outputs/category_metrics.csv`
- `outputs/threshold_analysis.csv`
- `outputs/plots/01_*.html` đến `06_*.html`

---

## 17. Hướng dẫn chạy kiểm thử

Toàn bộ kiểm thử tự động sử dụng mock cho Gemini API và không tiêu tốn quota trực tuyến:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Bộ kiểm thử xác minh đọc PDF/DOCX/TXT, tách đoạn theo tokenizer, dịch vụ embedding, `FaissVectorStore`, `GeminiClient`, `RAGPipeline`, bộ tính metric đánh giá và kiểm thử tích hợp giao diện Streamlit (`st.testing.v1.AppTest`).

---

## 18. Bảo mật và quyền riêng tư

- **Bảo vệ thông tin xác thực:** `GEMINI_API_KEY` được nạp từ `.env` cục bộ; tệp `.env`, `.streamlit/secrets.toml` và `.venv/` đều đã được liệt kê trong `.gitignore`. Lỗi hiển thị cho người dùng đã được lọc/ẩn thông tin nhạy cảm và không xuất stack trace thô.
- **Cô lập dữ liệu phiên làm việc:** Tài liệu tải lên, chỉ mục FAISS và lịch sử hội thoại được lưu trong RAM theo từng phiên `st.session_state`, không lưu vĩnh viễn ra ổ đĩa theo mặc định và không dùng `pickle`.
- **Truyền dữ liệu ra bên ngoài:** Khi bật chế độ sinh câu trả lời AI, câu hỏi, lịch sử hội thoại giới hạn và **chỉ các đoạn văn bản được truy xuất liên quan** (không gửi toàn bộ tài liệu gốc) sẽ được gửi đến Google Gemini API. Người dùng không nên tải lên tài liệu mật hoặc dữ liệu cá nhân nhạy cảm nếu chưa được phép.
- **Giới hạn an toàn:** Nội dung tài liệu tải lên được coi là dữ liệu không tin cậy và đặt trong khối phân tách riêng trong prompt; tuy nhiên biện pháp này giúp giảm thiểu chứ **không loại bỏ hoàn toàn** nguy cơ prompt injection. Kiểm tra mã `[S1]` hợp lệ cũng không đồng nghĩa với bảo đảm đúng sự thật tuyệt đối. Dự án là sản phẩm minh họa học thuật/portfolio, chưa được thiết kế cho môi trường sản xuất (production) có yêu cầu bảo mật doanh nghiệp.

---

## 19. Hạn chế và hướng phát triển

### Hạn chế hiện tại
1. **Chưa hỗ trợ OCR:** Tài liệu PDF dạng ảnh quét (scanned PDF) sẽ bị từ chối và báo cần OCR.
2. **Giới hạn ngữ cảnh của mô hình embedding:** `MiniLM-L12-v2` chỉ nhận tối đa `128` token mỗi chunk (khoảng 1–2 đoạn ngắn), dễ chia cắt ngữ cảnh dài.
3. **Quy mô benchmark nhỏ và giả lập:** Bộ đánh giá gồm `6` tài liệu giả lập và `60` câu hỏi tổng hợp, chưa phản ánh đầy đủ kho tài liệu thực tế lớn.
4. **Lọc ngoài phạm vi bằng ngưỡng cosine còn yếu:** Tại ngưỡng `0.35`, `0%` (`0/7`) câu hỏi ngoài phạm vi gần miền trong tập Held-out bị chặn ở bước truy xuất.
5. **Thất bại do ranh giới chunk:** Một số câu hỏi chi tiết (`Q25`) bị rớt khi câu chứa đáp án nằm vắt qua ranh giới chia đoạn.
6. **Khó khăn với câu hỏi đa bằng chứng (`multi_evidence`):** Top-5 đoạn đầu đôi khi bị chiếm bởi nhiều đoạn gần nghĩa từ cùng một chủ đề thay vì gom đủ cả 2–3 bằng chứng khác nhau (`Q51`, `Q52`).
7. **Phụ thuộc Gemini API ở bước sinh câu trả lời:** Cần kết nối mạng và quota hợp lệ (khi mất kết nối sẽ lùi về chế độ chỉ truy xuất).
8. **Nguy cơ suy diễn (hallucination):** Dù prompt yêu cầu bám sát nguồn, LLM vẫn có thể diễn giải sai chi tiết từ ngữ cảnh truy xuất.
9. **Giới hạn kiểm tra trích dẫn:** Kiểm tra ID `[S1]..[Sn]` chỉ xác nhận nguồn tồn tại trong danh sách truy xuất, chưa tự động kiểm chứng tính ủng hộ ngữ nghĩa (natural language inference / faithfulness).
10. **Kiểm thử sinh câu trả lời trực tiếp còn hạn chế:** Dự án mới chạy `9` lượt smoke test trực tiếp với Gemini qua các pha phát triển, chưa thực hiện bộ benchmark đánh giá chất lượng câu trả lời quy mô lớn.

### Hướng phát triển tương lai
- Kết hợp tìm kiếm ngữ nghĩa và tìm kiếm từ khóa (**Hybrid Search**: FAISS + BM25 / TF-IDF) để cải thiện truy xuất chính xác thực thể và con số.
- Bổ sung bước **Cross-Encoder Reranking** trên Top-k mở rộng (ví dụ Top-15 -> Top-5) cho câu hỏi đa bằng chứng.
- Cải tiến tách đoạn theo cấu trúc ngữ nghĩa / mục lục tài liệu (Semantic / Structure-aware Chunking).
- Tích hợp mô-đun **OCR** tùy chọn cho PDF ảnh quét.
- Mở rộng tập benchmark thực tế lớn hơn và xây dựng đánh giá định lượng cho tầng sinh câu trả lời (faithfulness, answer relevance).

---

## 20. Thông tin tác giả

- **Tác giả:** Mai Thi Dung
- **GitHub:** [https://github.com/MaiThiDungITDT65](https://github.com/MaiThiDungITDT65)
- **Minh bạch phát triển với sự hỗ trợ của AI:** Mã nguồn, kịch bản kiểm thử và tài liệu của dự án được thiết kế, triển khai và rà soát cùng công cụ hỗ trợ lập trình AI dưới sự định hướng kiến trúc, kiểm chứng thực nghiệm và phê duyệt từng giai đoạn của tác giả.
