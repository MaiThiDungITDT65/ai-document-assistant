"""Build and verify frozen evidence annotations and the 60-question retrieval benchmark."""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.document_loader import load_document

SAMPLE_DIR = PROJECT_ROOT / "data" / "sample_documents"
EVAL_DIR = PROJECT_ROOT / "data" / "evaluation"


def _find_verbatim_span(segment_text: str, phrase: str) -> tuple[str, int, int] | None:
    """Locate `phrase` inside `segment_text`, tolerating PDF line-wrap whitespace differences."""
    words = phrase.split()
    pattern = re.compile(r"\s+".join(re.escape(w) for w in words))
    match = pattern.search(segment_text)
    if match is None:
        return None
    return match.group(0), match.start(), match.end()


def build_evidence_annotations() -> list[dict]:
    """Create 48 stable passage-level evidence annotations verified against loaded docs."""
    docs_by_name = {
        path.name: load_document(path)
        for path in sorted(SAMPLE_DIR.iterdir())
        if path.is_file()
    }

    specs: list[tuple[str, str, str]] = [
        # --- Library (PDF) ---
        ("LIB_E01", "quy_dinh_thu_vien.pdf", "Người học tuyệt đối không cho người khác mượn thẻ để giao dịch tài liệu."),
        ("LIB_E02", "quy_dinh_thu_vien.pdf", "khu vực mượn trả và phòng đọc chính mở cửa từ 07:30 đến 21:00 từ Thứ Hai đến Thứ Sáu, và từ 08:00 đến 17:00 vào Thứ Bảy; thư viện đóng cửa vào Chủ nhật và các ngày nghỉ lễ"),
        ("LIB_E03", "quy_dinh_thu_vien.pdf", "Trong hai tuần cao điểm thi kết thúc học phần mỗi kỳ, phòng tự học tầng 3 mở cửa kéo dài đến 23:00 hằng ngày để hỗ trợ sinh viên ôn tập, yêu cầu xuất trình thẻ sinh viên sau 21:00."),
        ("LIB_E04", "quy_dinh_thu_vien.pdf", "Sinh viên bậc đại học được mượn về nhà tối đa 5 cuốn sách giáo trình hoặc sách tham khảo cùng lúc, với thời hạn mượn tiêu chuẩn là 14 ngày"),
        ("LIB_E05", "quy_dinh_thu_vien.pdf", "Học viên cao học và nghiên cứu sinh được mượn tối đa 8 cuốn sách trong thời hạn 21 ngày."),
        ("LIB_E06", "quy_dinh_thu_vien.pdf", "gia hạn trực tuyến qua cổng thư viện tối đa 2 lần cho mỗi cuốn sách, mỗi lần gia hạn được cộng thêm 7 ngày với điều kiện sách chưa quá hạn và chưa có bạn đọc khác đặt giữ trước."),
        ("LIB_E07", "quy_dinh_thu_vien.pdf", "mức phí phạt quá hạn được áp dụng là 5.000 đồng cho mỗi cuốn sách trên mỗi ngày trễ hạn, tính cả Thứ Bảy và Chủ nhật. Khi tài liệu quá hạn vượt quá 15 ngày hoặc tổng phí phạt chưa thanh toán vượt 100.000 đồng, hệ thống sẽ tạm khóa quyền mượn sách mới"),
        ("LIB_E08", "quy_dinh_thu_vien.pdf", "Thư viện cung cấp 6 phòng thảo luận nhóm cho nhóm từ 3 đến 8 sinh viên. Nhóm trưởng cần đặt lịch trực tuyến trước tối thiểu 24 giờ; mỗi nhóm được sử dụng tối đa 3 giờ mỗi ngày"),
        ("LIB_E09", "quy_dinh_thu_vien.pdf", "nếu không tìm mua được sách thay thế, người mượn phải bồi thường 150% giá bìa cộng thêm 30.000 đồng phí xử lý kỹ thuật và dán nhãn lại."),
        ("LIB_E10", "quy_dinh_thu_vien.pdf", "Sinh viên có thể truy cập kho bài báo điện tử và giáo trình số từ bên ngoài khuôn viên trường bằng tài khoản VPN sinh viên MTTU."),

        # --- Scholarship (DOCX) ---
        ("SCH_E01", "quy_dinh_hoc_bong.docx", "Sinh viên được xét học bổng Khuyến khích học tập khi hoàn thành tối thiểu 15 tín chỉ tính điểm trong học kỳ xét duyệt, không có học phần nào bị điểm F hoặc thi lại trong kỳ đó, và không vi phạm kỷ luật từ mức khiển trách trở lên."),
        ("SCH_E02", "quy_dinh_hoc_bong.docx", "Loại Khá: Điểm trung bình học kỳ (GPA) từ 3.00 đến 3.39 và điểm rèn luyện từ 75 điểm trở lên; mức cấp bằng 50% học phí học kỳ tiêu chuẩn."),
        ("SCH_E03", "quy_dinh_hoc_bong.docx", "Loại Giỏi: Điểm trung bình học kỳ từ 3.40 đến 3.69 và điểm rèn luyện từ 85 điểm trở lên; mức cấp bằng 80% học phí học kỳ tiêu chuẩn."),
        ("SCH_E04", "quy_dinh_hoc_bong.docx", "Loại Xuất sắc: Điểm trung bình học kỳ từ 3.70 trở lên và điểm rèn luyện từ 90 điểm trở lên; mức cấp bằng 100% học phí học kỳ tiêu chuẩn kèm 2.000.000 đồng phụ cấp tài liệu học tập."),
        ("SCH_E05", "quy_dinh_hoc_bong.docx", "Học bổng Tài năng Nghiên cứu khoa học: Dành cho sinh viên từ năm thứ hai trở lên có công trình nghiên cứu khoa học cấp trường được nghiệm thu đạt loại Tốt trở lên hoặc có bài báo công bố tại hội nghị khoa học uy tín trong danh mục của nhà trường. Mức học bổng cố định là 12.000.000 đồng mỗi năm học, kèm điều kiện nộp thư giới thiệu của giảng viên hướng dẫn chính thức."),
        ("SCH_E06", "quy_dinh_hoc_bong.docx", "Học bổng Vượt khó đồng hành: Hỗ trợ sinh viên thuộc hộ nghèo, hộ cận nghèo hoặc gia đình gặp khó khăn đột xuất có giấy xác nhận hợp lệ của chính quyền địa phương. Ứng viên cần đạt GPA học kỳ gần nhất từ 2.50 trở lên và điểm rèn luyện từ 70 trở lên. Mức hỗ trợ là 6.000.000 đồng mỗi học kỳ"),
        ("SCH_E07", "quy_dinh_hoc_bong.docx", "Thời hạn nộp hồ sơ chậm nhất là 17:00 ngày 15 tháng 10 đối với học kỳ 1 và 17:00 ngày 15 tháng 03 đối với học kỳ 2"),
        ("SCH_E08", "quy_dinh_hoc_bong.docx", "Hội đồng xét học bổng hoàn tất thẩm định trong vòng 15 ngày làm việc kể từ ngày hết hạn nộp hồ sơ và công bố danh sách dự kiến trong 5 ngày. Sinh viên có quyền gửi đơn kiến nghị rà soát kết quả trong vòng 5 ngày làm việc kể từ ngày công bố danh sách dự kiến."),
        ("SCH_E09", "quy_dinh_hoc_bong.docx", "Trong cùng một học kỳ, mỗi sinh viên chỉ được nhận một loại học bổng cấp trường có giá trị cao nhất (ngoại trừ phần thưởng đột xuất từ các cuộc thi học thuật cấp quốc gia hoặc quốc tế)."),

        # --- Registration (TXT) ---
        ("REG_E01", "huong_dan_dang_ky_hoc_phan.txt", "Đợt 1 (Ưu tiên): Dành cho sinh viên năm cuối dự kiến tốt nghiệp trong năm học và sinh viên tham gia chương trình trao đổi học thuật."),
        ("REG_E02", "huong_dan_dang_ky_hoc_phan.txt", "Đợt 3 (Điều chỉnh và rút học phần): Diễn ra trong 2 tuần đầu tiên của học kỳ để sinh viên đổi nhóm lớp, đăng ký bổ sung lớp còn chỗ hoặc rút học phần."),
        ("REG_E03", "huong_dan_dang_ky_hoc_phan.txt", "Trong mỗi học kỳ chính, sinh viên hệ đại học bình thường phải đăng ký tối thiểu 14 tín chỉ và tối đa 24 tín chỉ (không tính học phần Giáo dục thể chất và Giáo dục quốc phòng)."),
        ("REG_E04", "huong_dan_dang_ky_hoc_phan.txt", "Sinh viên đang bị cảnh báo học vụ ở mức 1 hoặc mức 2 chỉ được phép đăng ký tối đa 14 tín chỉ trong học kỳ kế tiếp"),
        ("REG_E05", "huong_dan_dang_ky_hoc_phan.txt", "Đối với học kỳ hè, sinh viên được đăng ký tối đa 8 tín chỉ nhằm học vượt hoặc học cải thiện điểm."),
        ("REG_E06", "huong_dan_dang_ky_hoc_phan.txt", "Một lớp học phần lý thuyết chỉ được mở chính thức khi có tối thiểu 20 sinh viên đăng ký hợp lệ sau Đợt 2. Riêng các học phần chuyên ngành hẹp năm thứ tư, ngưỡng sĩ số tối thiểu để mở lớp là 12 sinh viên"),
        ("REG_E07", "huong_dan_dang_ky_hoc_phan.txt", "Sinh viên rút học phần trong 2 tuần đầu của học kỳ (Đợt 3) sẽ không bị ghi nhận kết quả vào bảng điểm và được hoàn lại 100% học phí của học phần đã rút."),
        ("REG_E08", "huong_dan_dang_ky_hoc_phan.txt", "Từ đầu tuần thứ 3 đến hết tuần thứ 4 của học kỳ, sinh viên vẫn có thể gửi đơn xin rút học phần trên cổng đào tạo, nhưng không được hoàn lại học phí và học phần được ghi nhận điểm W (Rút học phần, không tính vào điểm trung bình tích lũy GPA)."),
        ("REG_E09", "huong_dan_dang_ky_hoc_phan.txt", "sinh viên phải hoàn tất thanh toán học phí chậm nhất trong vòng 10 ngày làm việc kể từ ngày chốt danh sách đăng ký. Trường hợp nộp học phí trễ quá 10 ngày làm việc nhưng trong vòng 30 ngày sẽ bị tính phí chậm nộp 2% mỗi tháng trên số dư còn thiếu. Nếu quá 30 ngày chưa hoàn tất nghĩa vụ tài chính mà không có đơn gia hạn được duyệt, kết quả đăng ký học phần của học kỳ đó sẽ bị hủy bỏ."),

        # --- AI Curriculum (PDF) ---
        ("AI_E01", "chuong_trinh_dao_tao_ai.pdf", "Chương trình đào tạo Cử nhân ngành Trí tuệ nhân tạo được thiết kế theo học chế tín chỉ với thời gian chuẩn là 4 năm (gồm 8 học kỳ chính). Sinh viên cần tích lũy tối thiểu 132 tín chỉ để đủ điều kiện xét công nhận tốt nghiệp đại học."),
        ("AI_E02", "chuong_trinh_dao_tao_ai.pdf", "Để đăng ký học phần Học máy cơ bản (mã IT3102), sinh viên bắt buộc phải hoàn thành đạt cả ba học phần tiên quyết gồm Cấu trúc dữ liệu và Giải thuật, Xác suất thống kê và Đại số tuyến tính."),
        ("AI_E03", "chuong_trinh_dao_tao_ai.pdf", "học phần Học máy cơ bản (IT3102) tiếp tục là điều kiện tiên quyết cho các môn chuyên sâu bắt buộc như Học sâu (mã AI4101), Xử lý ngôn ngữ tự nhiên (mã AI4203) và Thị giác máy tính nâng cao (mã AI4205)."),
        ("AI_E04", "chuong_trinh_dao_tao_ai.pdf", "Sinh viên năm thứ ba và năm thứ tư thực hiện đồ án nghiên cứu tại Phòng Lab AI được cấp tài khoản cụm máy chủ GPU nội bộ với hạn mức mặc định 40 giờ GPU mỗi tháng cho mỗi sinh viên."),
        ("AI_E05", "chuong_trinh_dao_tao_ai.pdf", "điểm tổng kết học phần chuyên ngành AI được đánh giá theo cơ cấu chuẩn: 20% chuyên cần và bài tập lập trình, 30% bài thi hoặc dự án nhóm giữa kỳ, và 50% bài thi hoặc bảo vệ dự án cuối kỳ."),
        ("AI_E06", "chuong_trinh_dao_tao_ai.pdf", "Ở học kỳ thứ 7, sinh viên bắt buộc tham gia kỳ Thực tập doanh nghiệp kéo dài tối thiểu 10 tuần làm việc toàn thời gian tại các công ty công nghệ đối tác hoặc phòng nghiên cứu được khoa phê duyệt."),
        ("AI_E07", "chuong_trinh_dao_tao_ai.pdf", "Để được đăng ký làm Khóa luận tốt nghiệp (10 tín chỉ) ở học kỳ cuối, sinh viên phải có điểm trung bình tích lũy (GPA) đạt từ 2.80 trở lên và đã hoàn tất ít nhất 105 tín chỉ tính đến thời điểm xét."),
        ("AI_E08", "chuong_trinh_dao_tao_ai.pdf", "sinh viên ngành Trí tuệ nhân tạo phải nộp chứng chỉ tiếng Anh đạt mức tối thiểu IELTS 6.0 (hoặc chứng chỉ quốc tế tương đương còn hiệu lực) cùng chứng chỉ Giáo dục quốc phòng và Giáo dục thể chất."),

        # --- Student Clubs (DOCX) ---
        ("CLUB_E01", "hoat_dong_cau_lac_bo.docx", "cần có tối thiểu 15 sinh viên sáng lập ký tên, 01 giảng viên hoặc cán bộ nhà trường đồng ý làm cố vấn chuyên môn, và nộp đề án tổ chức hoạt động gửi Phòng Công tác Sinh viên thẩm định trước ngày dự kiến ra mắt ít nhất 30 ngày."),
        ("CLUB_E02", "hoat_dong_cau_lac_bo.docx", "CLB Trí tuệ nhân tạo và Khoa học dữ liệu (MTTU AI Club): Sinh hoạt vào chiều Thứ Bảy từ 14:00 đến 16:30 tại phòng B204"),
        ("CLUB_E03", "hoat_dong_cau_lac_bo.docx", "CLB Robotics và Tự động hóa: Thực hành lắp ráp mạch và điều khiển robot vào sáng Chủ nhật từ 08:30 đến 11:30 tại Xưởng Cơ điện tử."),
        ("CLUB_E04", "hoat_dong_cau_lac_bo.docx", "Mỗi sinh viên được phép đăng ký là thành viên chính thức của tối đa 2 câu lạc bộ trong cùng một học kỳ"),
        ("CLUB_E05", "hoat_dong_cau_lac_bo.docx", "Các CLB được thu hội phí duy trì hoạt động nội bộ với mức trần không vượt quá 100.000 đồng mỗi học kỳ cho một thành viên"),
        ("CLUB_E06", "hoat_dong_cau_lac_bo.docx", "Thành viên tham gia tối thiểu 75% tổng số buổi sinh hoạt định kỳ của CLB trong học kỳ và hoàn thành nhiệm vụ được giao sẽ được đề nghị cộng 5 điểm rèn luyện mỗi học kỳ cho mỗi CLB (tổng điểm cộng từ hoạt động CLB không vượt quá 10 điểm trong một học kỳ). Thành viên Ban chủ nhiệm CLB hoàn thành tốt nhiệm vụ quản lý được cộng thêm 3 điểm rèn luyện."),
        ("CLUB_E07", "hoat_dong_cau_lac_bo.docx", "tài trợ kinh phí tối đa 8.000.000 đồng cho mỗi sự kiện, với điều kiện nộp kế hoạch chi tiết và dự toán ngân sách trước tối thiểu 21 ngày."),
        ("CLUB_E08", "hoat_dong_cau_lac_bo.docx", "Mọi sự kiện ngoài trời hoặc sự kiện có quy mô dự kiến trên 100 người tham dự bắt buộc phải có phương án đảm bảo an ninh trật tự, sơ tán và đầu mối hỗ trợ y tế được duyệt trước khi tổ chức."),

        # --- International Exchange (TXT, English) ---
        ("EXCH_E01", "international_exchange_program.txt", "enables full-time undergraduate students to study abroad for either one semester or one full academic year at 18 partner universities across Japan, South Korea, Germany, Singapore, and Australia."),
        ("EXCH_E02", "international_exchange_program.txt", "Have completed at least 2 full regular semesters (minimum 30 earned credits) at MTTU. - Maintain a minimum cumulative GPA of 3.10 on a 4.00 scale. - Have no active academic probation and no disciplinary record at the warning level or higher."),
        ("EXCH_E03", "international_exchange_program.txt", "English-taught programs (Germany, Singapore, Australia, and selected Japanese/Korean tracks): Minimum IELTS 6.5 overall (with no band below 5.5) or TOEFL iBT 85, valid on the application deadline."),
        ("EXCH_E04", "international_exchange_program.txt", "Japanese-taught programs (partner universities in Tokyo, Osaka, and Kyoto): Minimum JLPT N2 certificate. - Korean-taught programs (partner universities in Seoul and Daejeon): Minimum TOPIK Level 4 certificate."),
        ("EXCH_E05", "international_exchange_program.txt", "Fall Semester departure (September–December): Complete online application due by March 20. - Spring Semester departure (February–June): Complete online application due by September 20."),
        ("EXCH_E06", "international_exchange_program.txt", "a 500-word Statement of Study Plan, two academic recommendation letters from full-time faculty members, and a signed parent or guardian consent form if the student is under 20 years old on the application date."),
        ("EXCH_E07", "international_exchange_program.txt", "exchange students continue paying standard regular tuition at MTTU and receive a full tuition waiver from the host university."),
        ("EXCH_E08", "international_exchange_program.txt", "MTTU awards the International Mobility Grant of $1,500 USD per semester to the top 10 percent of nominated applicants ranked by cumulative GPA and interview performance."),
        ("EXCH_E09", "international_exchange_program.txt", "All outbound participants must purchase comprehensive international health and medical evacuation insurance with a minimum coverage limit of $50,000 USD prior to visa issuance."),
        ("EXCH_E10", "international_exchange_program.txt", "Exchange students must enroll in a full-time course load equivalent to at least 12 host-university credits per semester. Before departure, every student must have a Learning Agreement approved by their academic advisor and department chair"),
        ("EXCH_E11", "international_exchange_program.txt", "Within 14 days of returning to Vietnam, exchange students must submit their official host transcript and a 3-page Exchange Reflection Report to the Office of International Affairs."),
    ]

    annotations: list[dict] = []
    for ev_id, fname, phrase in specs:
        doc = docs_by_name[fname]
        found = None
        for seg in doc.segments:
            span = _find_verbatim_span(seg.text, phrase)
            if span is not None:
                found = (seg, span)
                break
        if found is None:
            raise AssertionError(f"Không tìm thấy bằng chứng '{ev_id}' trong '{fname}': {phrase!r}")

        seg, (verbatim_text, start_char, end_char) = found
        annotations.append(
            {
                "evidence_id": ev_id,
                "doc_id": doc.doc_id,
                "doc_filename": fname,
                "source_location": seg.source_location,
                "page_number": seg.page_number,
                "evidence_text": verbatim_text,
                "start_char": start_char,
                "end_char": end_char,
            }
        )

    return annotations


def build_benchmark_questions(annotations: list[dict]) -> list[dict]:
    """Create exactly 60 frozen questions: 20 dev and 40 held-out across 5 categories."""
    ev_to_doc = {item["evidence_id"]: item["doc_id"] for item in annotations}

    def q(
        qid: str,
        question: str,
        category: str,
        language: str,
        answerable: bool,
        ev_ids: list[str],
        expected_answer: str,
        split: str,
    ) -> dict:
        doc_ids = sorted({ev_to_doc[eid] for eid in ev_ids})
        return {
            "question_id": qid,
            "question": question,
            "category": category,
            "language": language,
            "answerable": answerable,
            "relevant_document_ids": doc_ids,
            "relevant_evidence_ids": ev_ids,
            "expected_answer": expected_answer,
            "split": split,
        }

    questions: list[dict] = [
        # ==================== DEVELOPMENT SET (20 questions) ====================
        # Direct factual (6 dev)
        q("Q01", "Sinh viên đại học được phép mượn tối đa bao nhiêu cuốn sách về nhà và trong thời hạn mấy ngày?", "direct_factual", "vi", True, ["LIB_E04"], "Tối đa 5 cuốn sách giáo trình/tham khảo trong 14 ngày.", "dev"),
        q("Q02", "Học bổng Khuyến khích học tập loại Giỏi yêu cầu GPA và điểm rèn luyện tối thiểu bao nhiêu?", "direct_factual", "vi", True, ["SCH_E03"], "GPA từ 3.40 đến 3.69 và điểm rèn luyện từ 85 trở lên (mức 80% học phí).", "dev"),
        q("Q03", "Trong học kỳ hè, sinh viên được đăng ký tối đa bao nhiêu tín chỉ?", "direct_factual", "vi", True, ["REG_E05"], "Tối đa 8 tín chỉ trong học kỳ hè.", "dev"),
        q("Q04", "Để tốt nghiệp ngành Trí tuệ nhân tạo ở MTTU, sinh viên cần tích lũy ít nhất bao nhiêu tín chỉ?", "direct_factual", "vi", True, ["AI_E01"], "Tối thiểu 132 tín chỉ trong 4 năm (8 học kỳ chính).", "dev"),
        q("Q05", "Câu lạc bộ AI và Khoa học dữ liệu sinh hoạt vào thời gian nào và tại phòng học nào?", "direct_factual", "vi", True, ["CLUB_E02"], "Chiều Thứ Bảy 14:00–16:30 tại phòng B204.", "dev"),
        q("Q06", "Hạn nộp hồ sơ xét học bổng học kỳ 1 là ngày giờ nào?", "direct_factual", "vi", True, ["SCH_E07"], "Chậm nhất 17:00 ngày 15 tháng 10 đối với học kỳ 1.", "dev"),

        # Paraphrased (5 dev)
        q("Q07", "Nếu tôi muốn mượn phòng họp nhóm ở thư viện thì cần đặt lịch trước bao lâu và ngồi tối đa mấy tiếng?", "paraphrased", "vi", True, ["LIB_E08"], "Đặt trực tuyến trước tối thiểu 24 giờ và sử dụng tối đa 3 giờ mỗi ngày (nhóm 3–8 người).", "dev"),
        q("Q08", "Sinh viên rút môn học ở tuần thứ ba có được lấy lại tiền học phí không và điểm trên bảng điểm ghi thế nào?", "paraphrased", "vi", True, ["REG_E08"], "Không được hoàn học phí; học phần được ghi nhận điểm W (không tính vào GPA).", "dev"),
        q("Q09", "Muốn đăng ký môn Học máy cơ bản IT3102 thì phải qua những môn nền tảng nào trước?", "paraphrased", "vi", True, ["AI_E02"], "Cần hoàn thành đạt Cấu trúc dữ liệu và Giải thuật, Xác suất thống kê và Đại số tuyến tính.", "dev"),
        q("Q10", "Thành viên tham gia câu lạc bộ đều đặn có được cộng thêm điểm rèn luyện không?", "paraphrased", "vi", True, ["CLUB_E06"], "Tham gia tối thiểu 75% số buổi và hoàn thành nhiệm vụ được cộng 5 điểm rèn luyện/học kỳ/CLB (tối đa 10 điểm).", "dev"),
        q("Q11", "Khoản hỗ trợ tài chính cho sinh viên có hoàn cảnh khó khăn là bao nhiêu tiền mỗi kỳ?", "paraphrased", "vi", True, ["SCH_E06"], "Học bổng Vượt khó đồng hành hỗ trợ 6.000.000 đồng mỗi học kỳ (GPA >= 2.50, rèn luyện >= 70).", "dev"),

        # Cross-language (3 dev)
        q("Q12", "Chương trình trao đổi sinh viên quốc tế yêu cầu điểm IELTS tối thiểu bao nhiêu để học bằng tiếng Anh?", "cross_language", "vi", True, ["EXCH_E03"], "Minimum IELTS 6.5 overall (no band below 5.5) or TOEFL iBT 85.", "dev"),
        q("Q13", "Khi đi trao đổi ở trường đối tác nước ngoài thì sinh viên đóng học phí ở trường nào?", "cross_language", "vi", True, ["EXCH_E07"], "Pay regular tuition at MTTU and receive a full tuition waiver at the host university.", "dev"),
        q("Q14", "What is the overdue book fine per day at the MTTU library?", "cross_language", "en", True, ["LIB_E07"], "5,000 VND per overdue book per day; borrowing is suspended if overdue > 15 days or unpaid fines > 100,000 VND.", "dev"),

        # Multi-evidence (3 dev)
        q("Q15", "Sinh viên đại học có thể gia hạn sách tối đa mấy lần và điều kiện để không bị khóa quyền mượn sách là gì?", "multi_evidence", "vi", True, ["LIB_E06", "LIB_E07"], "Gia hạn tối đa 2 lần (mỗi lần 7 ngày nếu chưa quá hạn và chưa có người đặt trước); tránh để sách quá hạn trên 15 ngày hoặc nợ phí phạt vượt 100.000 đồng.", "dev"),
        q("Q16", "Điều kiện GPA và chứng chỉ ngoại ngữ đầu ra đối với sinh viên muốn làm Khóa luận tốt nghiệp ngành AI là gì?", "multi_evidence", "vi", True, ["AI_E07", "AI_E08"], "Cần GPA tích lũy >= 2.80 và ít nhất 105 tín chỉ để làm Khóa luận; đồng thời đạt chuẩn đầu ra tiếng Anh tối thiểu IELTS 6.0.", "dev"),
        q("Q17", "Sinh viên đi trao đổi vào học kỳ mùa Thu phải nộp hồ sơ trước ngày nào và cần mua bảo hiểm y tế mức tối thiểu bao nhiêu?", "multi_evidence", "vi", True, ["EXCH_E05", "EXCH_E09"], "Hạn nộp kỳ mùa Thu là March 20; mức bảo hiểm y tế & sơ tán tối thiểu $50,000 USD.", "dev"),

        # Out-of-scope (3 dev)
        q("Q18", "Tiền thuê phòng ký túc xá sinh viên mỗi tháng tại cơ sở chính của MTTU là bao nhiêu?", "out_of_scope", "vi", False, [], "Không có thông tin về giá phòng ký túc xá trong bộ tài liệu.", "dev"),
        q("Q19", "Lệ phí cấp lại thẻ sinh viên bị mất tại phòng Công tác Sinh viên là bao nhiêu tiền?", "out_of_scope", "vi", False, [], "Bộ tài liệu không đề cập lệ phí cấp lại thẻ sinh viên.", "dev"),
        q("Q20", "Mức học phí thu cho mỗi tín chỉ của ngành Trí tuệ nhân tạo hiện nay là bao nhiêu đồng?", "out_of_scope", "vi", False, [], "Tài liệu không nêu đơn giá học phí theo tín chỉ.", "dev"),

        # ==================== HELD-OUT EVALUATION SET (40 questions) ====================
        # Direct factual (12 held-out)
        q("Q21", "Trong hai tuần cao điểm thi cuối kỳ, phòng tự học tầng 3 của thư viện mở đến mấy giờ tối?", "direct_factual", "vi", True, ["LIB_E03"], "Mở cửa kéo dài đến 23:00 hằng ngày (xuất trình thẻ sau 21:00).", "held_out"),
        q("Q22", "Học viên cao học và nghiên cứu sinh được mượn tối đa bao nhiêu cuốn sách và trong bao nhiêu ngày?", "direct_factual", "vi", True, ["LIB_E05"], "Tối đa 8 cuốn sách trong thời hạn 21 ngày.", "held_out"),
        q("Q23", "Nếu làm mất sách thư viện mà không mua được sách thay thế thì phải bồi thường theo tỷ lệ nào?", "direct_factual", "vi", True, ["LIB_E09"], "Bồi thường 150% giá bìa cộng 30.000 đồng phí xử lý kỹ thuật và dán nhãn lại.", "held_out"),
        q("Q24", "Mức học bổng Tài năng Nghiên cứu khoa học cố định là bao nhiêu tiền một năm học?", "direct_factual", "vi", True, ["SCH_E05"], "12.000.000 đồng mỗi năm học, kèm thư giới thiệu của giảng viên hướng dẫn.", "held_out"),
        q("Q25", "Học bổng Khuyến khích học tập loại Xuất sắc gồm những quyền lợi tài chính nào?", "direct_factual", "vi", True, ["SCH_E04"], "100% học phí học kỳ tiêu chuẩn kèm 2.000.000 đồng phụ cấp tài liệu học tập (GPA >= 3.70, rèn luyện >= 90).", "held_out"),
        q("Q26", "Sinh viên đang bị cảnh báo học vụ mức 1 hoặc mức 2 bị giới hạn đăng ký tối đa bao nhiêu tín chỉ?", "direct_factual", "vi", True, ["REG_E04"], "Tối đa 14 tín chỉ trong học kỳ kế tiếp.", "held_out"),
        q("Q27", "Một lớp học phần lý thuyết đại trà và môn chuyên ngành hẹp năm tư cần tối thiểu bao nhiêu sinh viên để được mở lớp?", "direct_factual", "vi", True, ["REG_E06"], "Lớp lý thuyết tối thiểu 20 sinh viên; chuyên ngành hẹp năm tư tối thiểu 12 sinh viên.", "held_out"),
        q("Q28", "Mỗi sinh viên năm 3 và năm 4 ngành AI được cấp hạn mức bao nhiêu giờ GPU mỗi tháng tại Phòng Lab AI?", "direct_factual", "vi", True, ["AI_E04"], "40 giờ GPU mỗi tháng cho mỗi sinh viên.", "held_out"),
        q("Q29", "Kỳ Thực tập doanh nghiệp ở học kỳ thứ 7 ngành Trí tuệ nhân tạo kéo dài tối thiểu bao nhiêu tuần?", "direct_factual", "vi", True, ["AI_E06"], "Tối thiểu 10 tuần làm việc toàn thời gian.", "held_out"),
        q("Q30", "Để thành lập một câu lạc bộ sinh viên mới, cần tối thiểu bao nhiêu sinh viên sáng lập và nộp đề án trước bao lâu?", "direct_factual", "vi", True, ["CLUB_E01"], "Tối thiểu 15 sinh viên sáng lập, 1 cố vấn, nộp đề án trước ít nhất 30 ngày.", "held_out"),
        q("Q31", "Hội phí sinh hoạt câu lạc bộ được phép thu tối đa bao nhiêu tiền mỗi học kỳ?", "direct_factual", "vi", True, ["CLUB_E05"], "Không vượt quá 100.000 đồng mỗi học kỳ cho một thành viên.", "held_out"),
        q("Q32", "Nhà trường tài trợ tối đa bao nhiêu tiền cho một sự kiện cấp trường do câu lạc bộ tổ chức?", "direct_factual", "vi", True, ["CLUB_E07"], "Tối đa 8.000.000 đồng/sự kiện khi nộp kế hoạch và dự toán trước tối thiểu 21 ngày.", "held_out"),

        # Paraphrased (9 held-out)
        q("Q33", "Cuối tuần vào Thứ Bảy và Chủ nhật thì thư viện trung tâm làm việc theo khung giờ nào?", "paraphrased", "vi", True, ["LIB_E02"], "Thứ Bảy mở 08:00–17:00; đóng cửa vào Chủ nhật và ngày lễ.", "held_out"),
        q("Q34", "Khi ở nhà bên ngoài khuôn viên trường, sinh viên làm sao để đọc tạp chí điện tử của thư viện?", "paraphrased", "vi", True, ["LIB_E10"], "Truy cập kho bài báo điện tử và giáo trình số từ bên ngoài qua tài khoản VPN sinh viên MTTU.", "held_out"),
        q("Q35", "Sinh viên bị rớt một môn hoặc chưa đủ 15 tín chỉ trong kỳ có đủ điều kiện xét học bổng Khuyến khích học tập không?", "paraphrased", "vi", True, ["SCH_E01"], "Không; phải hoàn thành tối thiểu 15 tín chỉ tính điểm, không có điểm F hay thi lại và không bị kỷ luật từ mức khiển trách.", "held_out"),
        q("Q36", "Nếu thấy danh sách học bổng dự kiến chưa chính xác thì sinh viên có mấy ngày để gửi đơn xem xét lại?", "paraphrased", "vi", True, ["SCH_E08"], "Trong vòng 5 ngày làm việc kể từ ngày công bố danh sách dự kiến.", "held_out"),
        q("Q37", "Có được nhận cùng lúc học bổng Xuất sắc và học bổng Tài năng nghiên cứu trong một học kỳ không?", "paraphrased", "vi", True, ["SCH_E09"], "Không; mỗi sinh viên chỉ được nhận một loại học bổng cấp trường có giá trị cao nhất trong cùng học kỳ.", "held_out"),
        q("Q38", "Những ai được ưu tiên chọn lớp ở đợt đăng ký đầu tiên và khi nào sinh viên có thể đổi nhóm lớp hoặc hủy môn không mất tiền?", "paraphrased", "vi", True, ["REG_E01"], "Đợt 1 ưu tiên sinh viên năm cuối sắp tốt nghiệp và sinh viên chương trình trao đổi học thuật.", "held_out"),
        q("Q39", "Nếu đóng học phí trễ hơn 30 ngày so với hạn chót thì kết quả đăng ký môn học sẽ bị xử lý ra sao?", "paraphrased", "vi", True, ["REG_E09"], "Trễ 10–30 ngày chịu phí 2%/tháng; quá 30 ngày không có đơn gia hạn sẽ bị hủy kết quả đăng ký học phần.", "held_out"),
        q("Q40", "Điểm tổng kết các môn chuyên ngành AI được chia tỷ trọng như thế nào giữa quá trình, giữa kỳ và cuối kỳ?", "paraphrased", "vi", True, ["AI_E05"], "20% chuyên cần/bài tập, 30% giữa kỳ/dự án nhóm, 50% cuối kỳ.", "held_out"),
        q("Q41", "Ban tổ chức sự kiện CLB dự kiến có khoảng 150 sinh viên tham dự ngoài trời cần chuẩn bị thêm yêu cầu bắt buộc gì?", "paraphrased", "vi", True, ["CLUB_E08"], "Phải có phương án đảm bảo an ninh trật tự, sơ tán và đầu mối hỗ trợ y tế được duyệt trước.", "held_out"),

        # Cross-language (7 held-out)
        q("Q42", "Sinh viên muốn đi trao đổi học thuật ở Nhật Bản hoặc Hàn Quốc bằng tiếng bản địa cần chứng chỉ ngoại ngữ nào?", "cross_language", "vi", True, ["EXCH_E04"], "JLPT N2 for Japanese-taught programs; TOPIK Level 4 for Korean-taught programs.", "held_out"),
        q("Q43", "Học bổng hỗ trợ đi lại (Mobility Grant) của MTTU trị giá bao nhiêu đô la Mỹ mỗi học kỳ và trao cho nhóm nào?", "cross_language", "vi", True, ["EXCH_E08"], "$1,500 USD per semester awarded to the top 10 percent of nominated applicants.", "held_out"),
        q("Q44", "Sau khi kết thúc chương trình trao đổi và trở về Việt Nam, sinh viên phải nộp báo cáo trong vòng bao nhiêu ngày?", "cross_language", "vi", True, ["EXCH_E11"], "Within 14 days of returning to Vietnam (official host transcript and 3-page Exchange Reflection Report).", "held_out"),
        q("Q45", "How many credits must an undergraduate exchange student take per semester abroad, and what document must be approved beforehand?", "cross_language", "en", True, ["EXCH_E10"], "At least 12 host-university credits per semester and a pre-approved Learning Agreement.", "held_out"),
        q("Q46", "What is the minimum GPA and credit requirement for the Merit Scholarship Fair (Khá) tier at MTTU?", "cross_language", "en", True, ["SCH_E02"], "GPA 3.00 to 3.39 and conduct score >= 75 (50% tuition coverage).", "held_out"),
        q("Q47", "How many student clubs can an MTTU student officially join in a single semester, and when does the Robotics Club meet?", "cross_language", "en", True, ["CLUB_E04"], "A student may officially join at most 2 clubs per semester.", "held_out"),
        q("Q48", "What happens if a student drops a course within the first two weeks of the semester at MTTU?", "cross_language", "en", True, ["REG_E07"], "The course is not recorded on the transcript and 100% of its tuition is refunded.", "held_out"),

        # Multi-evidence (5 held-out)
        q("Q49", "Khi muốn rút môn học trong 2 tuần đầu (Đợt 3) thì thuộc đợt đăng ký nào và có được hoàn lại học phí không?", "multi_evidence", "vi", True, ["REG_E02", "REG_E07"], "Thuộc Đợt 3 (Điều chỉnh và rút học phần trong 2 tuần đầu) và được hoàn 100% học phí môn đã rút.", "held_out"),
        q("Q50", "Môn Học máy cơ bản IT3102 đòi hỏi những môn tiên quyết nào và bản thân nó là điều kiện bắt buộc cho các môn chuyên sâu nào sau này?", "multi_evidence", "vi", True, ["AI_E02", "AI_E03"], "IT3102 đòi hỏi Cấu trúc dữ liệu & Giải thuật, Xác suất thống kê, Đại số tuyến tính; và là tiên quyết cho Học sâu (AI4101), Xử lý ngôn ngữ tự nhiên (AI4203) và Thị giác máy tính nâng cao (AI4205).", "held_out"),
        q("Q51", "Sinh viên muốn tham gia CLB Robotics cần biết lịch sinh hoạt ra sao và giới hạn tham gia tối đa mấy CLB trong học kỳ?", "multi_evidence", "vi", True, ["CLUB_E03", "CLUB_E04"], "CLB Robotics sinh hoạt sáng Chủ nhật 08:30–11:30 tại Xưởng Cơ điện tử; mỗi sinh viên tham gia tối đa 2 CLB/học kỳ.", "held_out"),
        q("Q52", "Điều kiện số tín chỉ, GPA tối thiểu và giấy tờ cần nộp để đăng ký chương trình trao đổi quốc tế gồm những gì?", "multi_evidence", "vi", True, ["EXCH_E02", "EXCH_E06"], "Hoàn thành ít nhất 2 học kỳ (>= 30 tín chỉ), GPA >= 3.10/4.00, không bị cảnh báo/kỷ luật; hồ sơ gồm bảng điểm, chứng chỉ ngoại ngữ, bài luận 500 từ, 2 thư giới thiệu và giấy đồng ý phụ huynh nếu dưới 20 tuổi.", "held_out"),
        q("Q53", "Sinh viên bậc đại học cần biết giờ mở cửa ngày thường của thư viện và không được cho ai mượn thẻ thư viện ra sao?", "multi_evidence", "vi", True, ["LIB_E01", "LIB_E02"], "Không cho người khác mượn thẻ giao dịch; thư viện mở 07:30–21:00 Thứ Hai–Thứ Sáu và 08:00–17:00 Thứ Bảy.", "held_out"),

        # Out-of-scope (7 held-out)
        q("Q54", "Giá vé gửi xe máy theo tháng tại hầm gửi xe sinh viên của trường MTTU là bao nhiêu?", "out_of_scope", "vi", False, [], "Không có thông tin về vé gửi xe trong bộ tài liệu.", "held_out"),
        q("Q55", "Mức đóng Bảo hiểm y tế (BHYT) bắt buộc cho sinh viên trong nước mỗi năm học là bao nhiêu tiền?", "out_of_scope", "vi", False, [], "Tài liệu chỉ đề cập bảo hiểm khi đi trao đổi quốc tế, không có mức đóng BHYT trong nước.", "held_out"),
        q("Q56", "Lịch nghỉ Tết Nguyên đán chính thức của sinh viên trường Đại học Kỹ thuật Minh Trí kéo dài bao nhiêu ngày?", "out_of_scope", "vi", False, [], "Không có thông tin về lịch nghỉ Tết Nguyên đán.", "held_out"),
        q("Q57", "Sinh viên năm hai muốn chuyển ngành từ Kỹ thuật Cơ khí sang ngành Trí tuệ nhân tạo cần nộp đơn ở đâu và GPA bao nhiêu?", "out_of_scope", "vi", False, [], "Không có quy định về thủ tục chuyển ngành học.", "held_out"),
        q("Q58", "Chính sách miễn giảm học phí theo nghị định nhà nước dành cho sinh viên là con thương binh liệt sĩ được nộp vào tháng mấy?", "out_of_scope", "vi", False, [], "Không có thông tin về chính sách miễn giảm học phí đối tượng chính sách.", "held_out"),
        q("Q59", "Số lượng chỗ ngồi và thực đơn cố định của nhà ăn căng-tin tầng trệt khu B gồm những gì?", "out_of_scope", "vi", False, [], "Không có thông tin về căng-tin trường.", "held_out"),
        q("Q60", "What is the minimum bank balance required by the German Embassy when MTTU students apply for a student visa?", "out_of_scope", "en", False, [], "The handbook does not specify German Embassy visa financial proof amounts.", "held_out"),
    ]

    # Verify exact benchmark constraints
    assert len(questions) == 60, f"Expected 60 questions, got {len(questions)}"
    cat_counts = Counter(item["category"] for item in questions)
    split_counts = Counter(item["split"] for item in questions)
    assert cat_counts == {
        "direct_factual": 18,
        "paraphrased": 14,
        "cross_language": 10,
        "multi_evidence": 8,
        "out_of_scope": 10,
    }, f"Unexpected category distribution: {cat_counts}"
    assert split_counts == {"dev": 20, "held_out": 40}, f"Unexpected split counts: {split_counts}"
    return questions


def write_dataset_readme(
    annotations: list[dict],
    questions: list[dict],
) -> None:
    """Write data/evaluation/README.md documenting the corpus, splits, and limitations."""
    dev_ev = {eid for q in questions if q["split"] == "dev" for eid in q["relevant_evidence_ids"]}
    held_ev = {eid for q in questions if q["split"] == "held_out" for eid in q["relevant_evidence_ids"]}
    shared_ev = sorted(dev_ev & held_ev)

    readme = f"""# Bộ dữ liệu đánh giá truy xuất thông tin (DocuMind AI Benchmark)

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
- Có **{len(annotations)}** đơn vị bằng chứng ổn định (`LIB_E01..LIB_E10`, `SCH_E01..SCH_E09`, `REG_E01..REG_E09`, `AI_E01..AI_E08`, `CLUB_E01..CLUB_E08`, `EXCH_E01..EXCH_E11`).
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
- **Tách biệt Dev / Held-out**: Tập `dev` và `held_out` được thiết kế ưu tiên sử dụng các đơn vị bằng chứng tách biệt. Số đơn vị bằng chứng trùng giữa 2 tập: {len(shared_ev)} ({", ".join(shared_ev) if shared_ev else "không có"}).
- **Nguyên tắc đóng băng**: Toàn bộ câu hỏi, đáp án kỳ vọng và gán nhãn `split` được cố định trước khi chạy thực nghiệm; không dùng kết quả `held_out` để chọn hoặc tinh chỉnh siêu tham số.

## 4. Hạn chế của bộ benchmark
- Kích thước nhỏ (6 tài liệu, 60 câu hỏi) và mang tính giả lập tổng hợp (synthetic), không đại diện đầy đủ cho kho tài liệu thực tế quy mô lớn hoặc đa lĩnh vực.
- Kết quả Recall@k và MRR phản ánh hiệu quả truy xuất đoạn văn bản, **không phải** độ chính xác câu trả lời của mô hình sinh Gemini.
"""
    (EVAL_DIR / "README.md").write_text(readme, encoding="utf-8")


def main() -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    annotations = build_evidence_annotations()
    questions = build_benchmark_questions(annotations)

    (EVAL_DIR / "evidence_annotations.json").write_text(
        json.dumps(annotations, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (EVAL_DIR / "benchmark_questions.json").write_text(
        json.dumps(questions, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_dataset_readme(annotations, questions)

    dev_ev = {eid for q in questions if q["split"] == "dev" for eid in q["relevant_evidence_ids"]}
    held_ev = {eid for q in questions if q["split"] == "held_out" for eid in q["relevant_evidence_ids"]}
    print(f"Annotations: {len(annotations)}")
    print(f"Questions: {len(questions)} (dev={sum(q['split']=='dev' for q in questions)}, held_out={sum(q['split']=='held_out' for q in questions)})")
    print(f"Shared evidence IDs between dev & held_out: {sorted(dev_ev & held_ev)}")


if __name__ == "__main__":
    main()
