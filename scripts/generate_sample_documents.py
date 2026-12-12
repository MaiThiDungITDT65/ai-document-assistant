"""Reproducible generator for the 6 fictional DocuMind AI sample documents."""

from __future__ import annotations

from pathlib import Path

import docx
import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DIR = PROJECT_ROOT / "data" / "sample_documents"
DISCLAIMER_VI = "Tài liệu giả lập phục vụ mục đích minh họa và kiểm thử hệ thống."


def _find_unicode_font() -> str:
    for candidate in (
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/segoeui.ttf"),
        Path("C:/Windows/Fonts/tahoma.ttf"),
    ):
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError("Không tìm thấy font TrueType hỗ trợ tiếng Việt trên hệ thống.")


def _write_pdf(path: Path, pages: list[str]) -> None:
    font_file = _find_unicode_font()
    pdf = pymupdf.open()
    try:
        for page_text in pages:
            page = pdf.new_page(width=595, height=842)
            page.insert_font(fontname="vnfont", fontfile=font_file)
            rect = pymupdf.Rect(48, 48, 547, 794)
            rc = page.insert_textbox(
                rect,
                page_text,
                fontname="vnfont",
                fontsize=10.5,
                lineheight=1.35,
            )
            if rc < 0:
                raise RuntimeError(f"Nội dung vượt khung trang PDF khi tạo '{path.name}'.")
        pdf.save(str(path))
    finally:
        pdf.close()


def _write_docx(path: Path, paragraphs: list[str]) -> None:
    doc = docx.Document()
    for para in paragraphs:
        doc.add_paragraph(para)
    doc.save(str(path))


def _write_txt(path: Path, content: str) -> None:
    path.write_text(content.strip() + "\n", encoding="utf-8")


def generate_all_sample_documents(output_dir: Path = SAMPLE_DIR) -> list[Path]:
    """Create all 6 original fictional sample documents in PDF, DOCX, and TXT formats."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. quy_dinh_thu_vien.pdf (4 pages, Vietnamese)
    lib_pages = [
        (
            f"{DISCLAIMER_VI}\n"
            "TRƯỜNG ĐẠI HỌC KỸ THUẬT MINH TRÍ (MTTU) — THƯ VIỆN TRUNG TÂM\n"
            "QUY ĐỊNH SỬ DỤNG THƯ VIỆN VÀ DỊCH VỤ HỌC LIỆU\n\n"
            "1. Đối tượng phục vụ và thẻ thư viện\n"
            "Tất cả sinh viên chính quy, học viên cao học, nghiên cứu sinh và giảng viên đang công tác "
            "tại Trường Đại học Kỹ thuật Minh Trí đều được cấp quyền sử dụng thư viện thông qua thẻ sinh viên tích hợp "
            "hoặc mã QR trên ứng dụng MTTU Campus. Người học tuyệt đối không cho người khác mượn thẻ để giao dịch tài liệu.\n\n"
            "2. Giờ mở cửa phục vụ\n"
            "Trong học kỳ thông thường, khu vực mượn trả và phòng đọc chính mở cửa từ 07:30 đến 21:00 từ Thứ Hai đến Thứ Sáu, "
            "và từ 08:00 đến 17:00 vào Thứ Bảy; thư viện đóng cửa vào Chủ nhật và các ngày nghỉ lễ theo quy định nhà nước.\n"
            "Trong hai tuần cao điểm thi kết thúc học phần mỗi kỳ, phòng tự học tầng 3 mở cửa kéo dài đến 23:00 hằng ngày "
            "để hỗ trợ sinh viên ôn tập, yêu cầu xuất trình thẻ sinh viên sau 21:00."
        ),
        (
            f"{DISCLAIMER_VI}\n"
            "3. Hạn mức mượn tài liệu và thời hạn giữ sách\n"
            "Sinh viên bậc đại học được mượn về nhà tối đa 5 cuốn sách giáo trình hoặc sách tham khảo cùng lúc, "
            "với thời hạn mượn tiêu chuẩn là 14 ngày kể từ ngày ghi nhận giao dịch tại quầy hoặc ki-ốt tự động.\n"
            "Học viên cao học và nghiên cứu sinh được mượn tối đa 8 cuốn sách trong thời hạn 21 ngày.\n"
            "Các đầu sách tham khảo quý hiếm, luận văn bản in và tạp chí chuyên ngành thuộc tủ sách ký hiệu R "
            "chỉ được phép đọc tại chỗ trong phòng tra cứu và không được mang ra khỏi thư viện.\n\n"
            "4. Quy định gia hạn và đặt giữ sách\n"
            "Người mượn có thể thực hiện gia hạn trực tuyến qua cổng thư viện tối đa 2 lần cho mỗi cuốn sách, "
            "mỗi lần gia hạn được cộng thêm 7 ngày với điều kiện sách chưa quá hạn và chưa có bạn đọc khác đặt giữ trước.\n"
            "Nếu sách đang có người mượn hết bản lưu hành, sinh viên có thể đặt giữ chỗ trực tuyến và nhận sách trong vòng 48 giờ "
            "kể từ khi nhận thông báo qua email trường."
        ),
        (
            f"{DISCLAIMER_VI}\n"
            "5. Xử lý quá hạn, làm mất hoặc hư hỏng tài liệu\n"
            "Trường hợp trả sách quá hạn, mức phí phạt quá hạn được áp dụng là 5.000 đồng cho mỗi cuốn sách trên mỗi ngày trễ hạn, "
            "tính cả Thứ Bảy và Chủ nhật. Khi tài liệu quá hạn vượt quá 15 ngày hoặc tổng phí phạt chưa thanh toán vượt 100.000 đồng, "
            "hệ thống sẽ tạm khóa quyền mượn sách mới của sinh viên cho đến khi hoàn tất nghĩa vụ.\n"
            "Nếu làm mất hoặc làm hư hỏng nặng không thể phục chế, người mượn phải bồi thường bằng một bản sách mới đúng tên, đúng tác giả "
            "và cùng hoặc mới hơn lần xuất bản; nếu không tìm mua được sách thay thế, người mượn phải bồi thường 150% giá bìa "
            "cộng thêm 30.000 đồng phí xử lý kỹ thuật và dán nhãn lại.\n\n"
            "6. Đặt phòng học nhóm\n"
            "Thư viện cung cấp 6 phòng thảo luận nhóm cho nhóm từ 3 đến 8 sinh viên. Nhóm trưởng cần đặt lịch trực tuyến trước tối thiểu 24 giờ; "
            "mỗi nhóm được sử dụng tối đa 3 giờ mỗi ngày và phòng sẽ bị hủy tự động nếu quá 15 phút kể từ giờ đặt mà không có thành viên nhận phòng."
        ),
        (
            f"{DISCLAIMER_VI}\n"
            "7. Nội quy trật tự và bảo quản cơ sở vật chất\n"
            "Sinh viên giữ im lặng tuyệt đối tại khu vực phòng đọc yên tĩnh tầng 2 và tầng 3, chuyển điện thoại sang chế độ rung. "
            "Không mang đồ ăn, nước uống có đường hoặc vật dễ cháy vào khu vực kho sách; chỉ cho phép mang bình nước lọc có nắp đậy kín.\n\n"
            "8. Tài nguyên số và thủ tục thanh toán ra trường\n"
            "Sinh viên có thể truy cập kho bài báo điện tử và giáo trình số từ bên ngoài khuôn viên trường bằng tài khoản VPN sinh viên MTTU. "
            "Tài khoản thư viện chỉ dùng phục vụ học tập và nghiên cứu, nghiêm cấm tải hàng loạt tự động trái phép.\n"
            "Trước khi xét tốt nghiệp hoặc làm thủ tục chuyển trường, sinh viên bắt buộc trả toàn bộ sách đang mượn và thanh toán hết phí phạt (nếu có) "
            "để nhận xác nhận hoàn tất nghĩa vụ thư viện trên hệ thống."
        ),
    ]
    lib_path = output_dir / "quy_dinh_thu_vien.pdf"
    _write_pdf(lib_path, lib_pages)

    # 2. quy_dinh_hoc_bong.docx (Vietnamese)
    sch_paragraphs = [
        DISCLAIMER_VI,
        "TRƯỜNG ĐẠI HỌC KỸ THUẬT MINH TRÍ (MTTU) — PHÒNG CÔNG TÁC SINH VIÊN",
        "QUY ĐỊNH XÉT CẤP HỌC BỔNG SINH VIÊN HỆ ĐẠI HỌC CHÍNH QUY",
        (
            "1. Phạm vi và nguyên tắc chung: Quy định này áp dụng cho sinh viên đại học chính quy đang theo học đúng tiến độ tại MTTU. "
            "Việc xét cấp học bổng được thực hiện công khai theo từng học kỳ chính hoặc theo năm học dựa trên kết quả học tập, "
            "điểm rèn luyện và hồ sơ minh chứng hợp lệ."
        ),
        (
            "2. Học bổng Khuyến khích học tập theo học kỳ: Sinh viên được xét học bổng Khuyến khích học tập khi hoàn thành tối thiểu "
            "15 tín chỉ tính điểm trong học kỳ xét duyệt, không có học phần nào bị điểm F hoặc thi lại trong kỳ đó, và không vi phạm kỷ luật từ mức khiển trách trở lên."
        ),
        (
            "3. Các mức Học bổng Khuyến khích học tập:\n"
            "- Loại Khá: Điểm trung bình học kỳ (GPA) từ 3.00 đến 3.39 và điểm rèn luyện từ 75 điểm trở lên; mức cấp bằng 50% học phí học kỳ tiêu chuẩn.\n"
            "- Loại Giỏi: Điểm trung bình học kỳ từ 3.40 đến 3.69 và điểm rèn luyện từ 85 điểm trở lên; mức cấp bằng 80% học phí học kỳ tiêu chuẩn.\n"
            "- Loại Xuất sắc: Điểm trung bình học kỳ từ 3.70 trở lên và điểm rèn luyện từ 90 điểm trở lên; mức cấp bằng 100% học phí học kỳ tiêu chuẩn kèm 2.000.000 đồng phụ cấp tài liệu học tập."
        ),
        (
            "4. Học bổng Tài năng Nghiên cứu khoa học: Dành cho sinh viên từ năm thứ hai trở lên có công trình nghiên cứu khoa học cấp trường "
            "được nghiệm thu đạt loại Tốt trở lên hoặc có bài báo công bố tại hội nghị khoa học uy tín trong danh mục của nhà trường. "
            "Mức học bổng cố định là 12.000.000 đồng mỗi năm học, kèm điều kiện nộp thư giới thiệu của giảng viên hướng dẫn chính thức."
        ),
        (
            "5. Học bổng Vượt khó đồng hành: Hỗ trợ sinh viên thuộc hộ nghèo, hộ cận nghèo hoặc gia đình gặp khó khăn đột xuất có giấy xác nhận hợp lệ "
            "của chính quyền địa phương. Ứng viên cần đạt GPA học kỳ gần nhất từ 2.50 trở lên và điểm rèn luyện từ 70 trở lên. "
            "Mức hỗ trợ là 6.000.000 đồng mỗi học kỳ, xét tối đa 30 suất mỗi kỳ."
        ),
        (
            "6. Hồ sơ và thời hạn nộp đơn xét học bổng: Sinh viên nộp hồ sơ trực tuyến trên Cổng thông tin Sinh viên MTTU kèm bảng điểm trích xuất và minh chứng bản scan PDF. "
            "Thời hạn nộp hồ sơ chậm nhất là 17:00 ngày 15 tháng 10 đối với học kỳ 1 và 17:00 ngày 15 tháng 03 đối với học kỳ 2; "
            "các hồ sơ nộp trễ sau thời điểm hệ thống đóng cổng sẽ không được giải quyết."
        ),
        (
            "7. Quy trình xét duyệt, công bố và khiếu nại: Hội đồng xét học bổng hoàn tất thẩm định trong vòng 15 ngày làm việc kể từ ngày hết hạn nộp hồ sơ "
            "và công bố danh sách dự kiến trong 5 ngày. Sinh viên có quyền gửi đơn kiến nghị rà soát kết quả trong vòng 5 ngày làm việc kể từ ngày công bố danh sách dự kiến."
        ),
        (
            "8. Quy tắc chống trùng lặp học bổng: Trong cùng một học kỳ, mỗi sinh viên chỉ được nhận một loại học bổng cấp trường có giá trị cao nhất "
            "(ngoại trừ phần thưởng đột xuất từ các cuộc thi học thuật cấp quốc gia hoặc quốc tế). Tiền học bổng được chuyển khoản trực tiếp vào tài khoản ngân hàng sinh viên đã xác thực "
            "hoặc khấu trừ trực tiếp vào học phí kỳ kế tiếp theo đăng ký của sinh viên."
        ),
    ]
    sch_path = output_dir / "quy_dinh_hoc_bong.docx"
    _write_docx(sch_path, sch_paragraphs)

    # 3. huong_dan_dang_ky_hoc_phan.txt (UTF-8, Vietnamese)
    reg_text = f"""{DISCLAIMER_VI}
TRƯỜNG ĐẠI HỌC KỸ THUẬT MINH TRÍ (MTTU) — PHÒNG ĐÀO TẠO
HƯỚNG DẪN ĐĂNG KÝ HỌC PHẦN VÀ QUẢN LÝ TÍN CHỈ

1. Mục đích và hệ thống thực hiện
Sinh viên thực hiện đăng ký học phần trực tuyến trên Cổng Đào tạo MTTU-Portal trước khi bắt đầu mỗi học kỳ. Tài khoản đăng nhập được bảo mật bằng xác thực hai lớp và sinh viên chịu trách nhiệm hoàn toàn đối với lịch học đã xác nhận cuối cùng.

2. Ba đợt đăng ký học phần trong mỗi học kỳ chính
Quy trình đăng ký mỗi học kỳ chính được chia thành ba đợt rõ ràng:
- Đợt 1 (Ưu tiên): Dành cho sinh viên năm cuối dự kiến tốt nghiệp trong năm học và sinh viên tham gia chương trình trao đổi học thuật.
- Đợt 2 (Đại trà): Mở theo từng khóa tuyển sinh và ngành đào tạo để sinh viên đăng ký các học phần theo kế hoạch học tập chuẩn.
- Đợt 3 (Điều chỉnh và rút học phần): Diễn ra trong 2 tuần đầu tiên của học kỳ để sinh viên đổi nhóm lớp, đăng ký bổ sung lớp còn chỗ hoặc rút học phần.

3. Hạn mức số tín chỉ đăng ký
Trong mỗi học kỳ chính, sinh viên hệ đại học bình thường phải đăng ký tối thiểu 14 tín chỉ và tối đa 24 tín chỉ (không tính học phần Giáo dục thể chất và Giáo dục quốc phòng).
Sinh viên đang bị cảnh báo học vụ ở mức 1 hoặc mức 2 chỉ được phép đăng ký tối đa 14 tín chỉ trong học kỳ kế tiếp để tập trung cải thiện điểm số.
Đối với học kỳ hè, sinh viên được đăng ký tối đa 8 tín chỉ nhằm học vượt hoặc học cải thiện điểm.

4. Điều kiện tiên quyết và sĩ số mở lớp
Hệ thống MTTU-Portal tự động kiểm tra học phần tiên quyết và học phần học trước ngay tại bước chọn lớp; sinh viên chưa đạt điểm tối thiểu D trở lên ở môn tiên quyết sẽ không thể đăng ký môn kế tiếp.
Một lớp học phần lý thuyết chỉ được mở chính thức khi có tối thiểu 20 sinh viên đăng ký hợp lệ sau Đợt 2. Riêng các học phần chuyên ngành hẹp năm thứ tư, ngưỡng sĩ số tối thiểu để mở lớp là 12 sinh viên; lớp không đủ sĩ số sẽ bị hủy và thông báo trước Đợt 3.

5. Quy định rút học phần và điểm W
Sinh viên rút học phần trong 2 tuần đầu của học kỳ (Đợt 3) sẽ không bị ghi nhận kết quả vào bảng điểm và được hoàn lại 100% học phí của học phần đã rút.
Từ đầu tuần thứ 3 đến hết tuần thứ 4 của học kỳ, sinh viên vẫn có thể gửi đơn xin rút học phần trên cổng đào tạo, nhưng không được hoàn lại học phí và học phần được ghi nhận điểm W (Rút học phần, không tính vào điểm trung bình tích lũy GPA).
Sau tuần thứ 4 của học kỳ, sinh viên không được phép rút học phần; nếu tự ý bỏ học sẽ nhận điểm F.

6. Thời hạn đóng học phí và xử lý trễ hạn
Sau khi kết thúc Đợt 3, phòng Tài chính phát hành thông báo học phí chính thức; sinh viên phải hoàn tất thanh toán học phí chậm nhất trong vòng 10 ngày làm việc kể từ ngày chốt danh sách đăng ký.
Trường hợp nộp học phí trễ quá 10 ngày làm việc nhưng trong vòng 30 ngày sẽ bị tính phí chậm nộp 2% mỗi tháng trên số dư còn thiếu. Nếu quá 30 ngày chưa hoàn tất nghĩa vụ tài chính mà không có đơn gia hạn được duyệt, kết quả đăng ký học phần của học kỳ đó sẽ bị hủy bỏ.
"""
    reg_path = output_dir / "huong_dan_dang_ky_hoc_phan.txt"
    _write_txt(reg_path, reg_text)

    # 4. chuong_trinh_dao_tao_ai.pdf (4 pages, Vietnamese)
    ai_pages = [
        (
            f"{DISCLAIMER_VI}\n"
            "TRƯỜNG ĐẠI HỌC KỸ THUẬT MINH TRÍ (MTTU) — KHOA KHOA HỌC DỮ LIỆU VÀ AI\n"
            "CHƯƠNG TRÌNH ĐÀO TẠO CỬ NHÂN NGÀNH TRÍ TUỆ NHÂN TẠO (MÃ NGÀNH: 7480107-AI)\n\n"
            "1. Thời gian đào tạo và tổng khối lượng kiến thức\n"
            "Chương trình đào tạo Cử nhân ngành Trí tuệ nhân tạo được thiết kế theo học chế tín chỉ với thời gian chuẩn là 4 năm (gồm 8 học kỳ chính). "
            "Sinh viên cần tích lũy tối thiểu 132 tín chỉ để đủ điều kiện xét công nhận tốt nghiệp đại học.\n\n"
            "2. Cấu trúc phân bổ 132 tín chỉ\n"
            "Tổng số 132 tín chỉ được phân bổ thành các khối kiến thức như sau:\n"
            "- Khối kiến thức giáo dục đại cương (Toán cao cấp, Triết học, Ngoại ngữ): 34 tín chỉ.\n"
            "- Khối kiến thức cơ sở ngành (Lập trình, Cấu trúc dữ liệu, Cơ sở dữ liệu, Xác suất): 42 tín chỉ.\n"
            "- Khối kiến thức chuyên ngành bắt buộc (Học máy, Học sâu, Thị giác, NLP, Đạo đức AI): 28 tín chỉ.\n"
            "- Khối kiến thức tự chọn định hướng chuyên sâu: 14 tín chỉ.\n"
            "- Thực tập doanh nghiệp: 4 tín chỉ.\n"
            "- Khóa luận tốt nghiệp hoặc Đồ án và chuyên đề thay thế: 10 tín chỉ."
        ),
        (
            f"{DISCLAIMER_VI}\n"
            "3. Hệ thống học phần nền tảng và điều kiện tiên quyết\n"
            "Trong năm nhất, sinh viên học các môn nền tảng gồm Giải tích 1, Đại số tuyến tính, Xác suất thống kê và Nhập môn Lập trình Python. "
            "Môn Nhập môn Lập trình Python là học phần tiên quyết bắt buộc trước khi sinh viên học Cấu trúc dữ liệu và Giải thuật.\n\n"
            "Để đăng ký học phần Học máy cơ bản (mã IT3102), sinh viên bắt buộc phải hoàn thành đạt cả ba học phần tiên quyết gồm Cấu trúc dữ liệu và Giải thuật, "
            "Xác suất thống kê và Đại số tuyến tính.\n\n"
            "Ở năm thứ ba và năm thứ tư, học phần Học máy cơ bản (IT3102) tiếp tục là điều kiện tiên quyết cho các môn chuyên sâu bắt buộc "
            "như Học sâu (mã AI4101), Xử lý ngôn ngữ tự nhiên (mã AI4203) và Thị giác máy tính nâng cao (mã AI4205)."
        ),
        (
            f"{DISCLAIMER_VI}\n"
            "4. Hai định hướng chuyên sâu tự chọn\n"
            "Từ học kỳ 5, sinh viên chọn theo một trong hai định hướng chuyên sâu tự chọn (14 tín chỉ):\n"
            "- Định hướng 1 (Thị giác máy tính và Robot thông minh): Tập trung vào nhận dạng ảnh y tế, tái tạo 3D, điều khiển tự hành và hệ thống nhúng AI.\n"
            "- Định hướng 2 (Ngôn ngữ tự nhiên và Hệ thống LLM/RAG): Tập trung vào mô hình ngôn ngữ lớn, truy xuất thông tin ngữ nghĩa, tìm kiếm vector và đánh giá chất lượng sinh văn bản.\n\n"
            "5. Hạ tầng phòng Lab GPU và cơ cấu chấm điểm\n"
            "Sinh viên năm thứ ba và năm thứ tư thực hiện đồ án nghiên cứu tại Phòng Lab AI được cấp tài khoản cụm máy chủ GPU nội bộ với hạn mức mặc định 40 giờ GPU mỗi tháng cho mỗi sinh viên.\n"
            "Trừ các môn thực tập và khóa luận, điểm tổng kết học phần chuyên ngành AI được đánh giá theo cơ cấu chuẩn: 20% chuyên cần và bài tập lập trình, "
            "30% bài thi hoặc dự án nhóm giữa kỳ, và 50% bài thi hoặc bảo vệ dự án cuối kỳ."
        ),
        (
            f"{DISCLAIMER_VI}\n"
            "6. Thực tập doanh nghiệp và Khóa luận tốt nghiệp\n"
            "Ở học kỳ thứ 7, sinh viên bắt buộc tham gia kỳ Thực tập doanh nghiệp kéo dài tối thiểu 10 tuần làm việc toàn thời gian tại các công ty công nghệ đối tác hoặc phòng nghiên cứu được khoa phê duyệt.\n\n"
            "Để được đăng ký làm Khóa luận tốt nghiệp (10 tín chỉ) ở học kỳ cuối, sinh viên phải có điểm trung bình tích lũy (GPA) đạt từ 2.80 trở lên "
            "và đã hoàn tất ít nhất 105 tín chỉ tính đến thời điểm xét. Sinh viên có GPA tích lũy dưới 2.80 sẽ thực hiện Đồ án tốt nghiệp 6 tín chỉ kết hợp 1 học phần chuyên đề tự chọn 4 tín chỉ.\n\n"
            "7. Chuẩn đầu ra ngoại ngữ và chứng chỉ bổ sung\n"
            "Trước khi xét tốt nghiệp, ngoài việc hoàn thành đủ 132 tín chỉ chuyên môn, sinh viên ngành Trí tuệ nhân tạo phải nộp chứng chỉ tiếng Anh đạt mức tối thiểu IELTS 6.0 "
            "(hoặc chứng chỉ quốc tế tương đương còn hiệu lực) cùng chứng chỉ Giáo dục quốc phòng và Giáo dục thể chất."
        ),
    ]
    ai_path = output_dir / "chuong_trinh_dao_tao_ai.pdf"
    _write_pdf(ai_path, ai_pages)

    # 5. hoat_dong_cau_lac_bo.docx (Vietnamese)
    club_paragraphs = [
        DISCLAIMER_VI,
        "TRƯỜNG ĐẠI HỌC KỸ THUẬT MINH TRÍ (MTTU) — PHÒNG CÔNG TÁC SINH VIÊN VÀ ĐOÀN HỘI",
        "QUY CHẾ TỔ CHỨC VÀ HOẠT ĐỘNG CÁC CÂU LẠC BỘ SINH VIÊN",
        (
            "1. Điều kiện thành lập câu lạc bộ mới: Nhóm sinh viên có nguyện vọng thành lập câu lạc bộ (CLB) mới trực thuộc trường "
            "cần có tối thiểu 15 sinh viên sáng lập ký tên, 01 giảng viên hoặc cán bộ nhà trường đồng ý làm cố vấn chuyên môn, "
            "và nộp đề án tổ chức hoạt động gửi Phòng Công tác Sinh viên thẩm định trước ngày dự kiến ra mắt ít nhất 30 ngày."
        ),
        (
            "2. Danh mục các câu lạc bộ tiêu biểu và lịch sinh hoạt định kỳ:\n"
            "- CLB Trí tuệ nhân tạo và Khoa học dữ liệu (MTTU AI Club): Sinh hoạt vào chiều Thứ Bảy từ 14:00 đến 16:30 tại phòng B204, tập trung seminar bài báo và giải bài toán thực tế.\n"
            "- CLB Robotics và Tự động hóa: Thực hành lắp ráp mạch và điều khiển robot vào sáng Chủ nhật từ 08:30 đến 11:30 tại Xưởng Cơ điện tử.\n"
            "- CLB Tiếng Anh giao tiếp (English Corner): Sinh hoạt tối Thứ Tư từ 18:00 đến 19:30 tại sảnh C102.\n"
            "- CLB Âm nhạc và Guitar: Tập luyện định kỳ tối Thứ Năm từ 18:30 đến 20:30 tại Nhà văn hóa sinh viên."
        ),
        (
            "3. Giới hạn tham gia và quy định hội phí: Mỗi sinh viên được phép đăng ký là thành viên chính thức của tối đa 2 câu lạc bộ trong cùng một học kỳ "
            "để đảm bảo cân bằng giữa học tập và ngoại khóa. Các CLB được thu hội phí duy trì hoạt động nội bộ với mức trần không vượt quá 100.000 đồng mỗi học kỳ cho một thành viên "
            "và phải công khai sổ thu chi cuối kỳ cho toàn thể thành viên."
        ),
        (
            "4. Quyền lợi cộng điểm rèn luyện: Thành viên tham gia tối thiểu 75% tổng số buổi sinh hoạt định kỳ của CLB trong học kỳ và hoàn thành nhiệm vụ được giao "
            "sẽ được đề nghị cộng 5 điểm rèn luyện mỗi học kỳ cho mỗi CLB (tổng điểm cộng từ hoạt động CLB không vượt quá 10 điểm trong một học kỳ). "
            "Thành viên Ban chủ nhiệm CLB hoàn thành tốt nhiệm vụ quản lý được cộng thêm 3 điểm rèn luyện."
        ),
        (
            "5. Hỗ trợ kinh phí sự kiện cấp trường: Các CLB tổ chức hội thảo học thuật, cuộc thi lập trình hoặc ngày hội văn hóa cấp trường "
            "có thể đề xuất nhà trường tài trợ kinh phí tối đa 8.000.000 đồng cho mỗi sự kiện, với điều kiện nộp kế hoạch chi tiết và dự toán ngân sách trước tối thiểu 21 ngày."
        ),
        (
            "6. Quy định an toàn và kỷ luật tài chính: Mọi sự kiện ngoài trời hoặc sự kiện có quy mô dự kiến trên 100 người tham dự "
            "bắt buộc phải có phương án đảm bảo an ninh trật tự, sơ tán và đầu mối hỗ trợ y tế được duyệt trước khi tổ chức. "
            "Nghiêm cấm sử dụng quỹ hoặc tài sản của câu lạc bộ cho mục đích cá nhân; mọi vi phạm sẽ bị đình chỉ hoạt động CLB và xử lý kỷ luật theo nội quy sinh viên."
        ),
    ]
    club_path = output_dir / "hoat_dong_cau_lac_bo.docx"
    _write_docx(club_path, club_paragraphs)

    # 6. international_exchange_program.txt (UTF-8, substantial English content)
    exch_text = f"""{DISCLAIMER_VI}
MINH TRI TECH UNIVERSITY (MTTU) — OFFICE OF INTERNATIONAL AFFAIRS
INTERNATIONAL STUDENT EXCHANGE PROGRAM HANDBOOK

1. Program Overview and Partner Network
The MTTU International Student Exchange Program enables full-time undergraduate students to study abroad for either one semester or one full academic year at 18 partner universities across Japan, South Korea, Germany, Singapore, and Australia. The program is designed to broaden academic perspectives, strengthen foreign language competence, and promote cross-cultural collaboration.

2. Academic Eligibility Criteria
To be eligible for outbound exchange nomination, an applicant must satisfy all of the following baseline conditions at the time of application:
- Have completed at least 2 full regular semesters (minimum 30 earned credits) at MTTU.
- Maintain a minimum cumulative GPA of 3.10 on a 4.00 scale.
- Have no active academic probation and no disciplinary record at the warning level or higher.
- Demonstrate verified foreign language proficiency matching the host institution's instruction track.

3. Foreign Language Proficiency Requirements
Language requirements depend on the medium of instruction selected at the host university:
- English-taught programs (Germany, Singapore, Australia, and selected Japanese/Korean tracks): Minimum IELTS 6.5 overall (with no band below 5.5) or TOEFL iBT 85, valid on the application deadline.
- Japanese-taught programs (partner universities in Tokyo, Osaka, and Kyoto): Minimum JLPT N2 certificate.
- Korean-taught programs (partner universities in Seoul and Daejeon): Minimum TOPIK Level 4 certificate.
Mock test scores or institutional placement letters are not accepted in place of official standardized certificates.

4. Application Deadlines and Required Dossier
Exchange applications are reviewed twice per year according to strict deadlines:
- Fall Semester departure (September–December): Complete online application due by March 20.
- Spring Semester departure (February–June): Complete online application due by September 20.
Each candidate must upload an official English-language MTTU transcript, valid language certificate, a 500-word Statement of Study Plan, two academic recommendation letters from full-time faculty members, and a signed parent or guardian consent form if the student is under 20 years old on the application date.

5. Tuition Fees, Mobility Grants, and Insurance
Under bilateral tuition-waiver agreements, exchange students continue paying standard regular tuition at MTTU and receive a full tuition waiver from the host university. Travel, housing, visa, and daily living costs remain the responsibility of the student unless covered by an external grant.
To support high-achieving students, MTTU awards the International Mobility Grant of $1,500 USD per semester to the top 10 percent of nominated applicants ranked by cumulative GPA and interview performance.
All outbound participants must purchase comprehensive international health and medical evacuation insurance with a minimum coverage limit of $50,000 USD prior to visa issuance.

6. Course Load, Credit Transfer, and Return Obligations
Exchange students must enroll in a full-time course load equivalent to at least 12 host-university credits per semester. Before departure, every student must have a Learning Agreement approved by their academic advisor and department chair specifying which host courses map to MTTU curriculum equivalents.
Passing grades earned abroad are converted and recorded on the MTTU transcript as Credit/Pass equivalents without adding artificial GPA bonus points. Within 14 days of returning to Vietnam, exchange students must submit their official host transcript and a 3-page Exchange Reflection Report to the Office of International Affairs.
"""
    exch_path = output_dir / "international_exchange_program.txt"
    _write_txt(exch_path, exch_text)

    return [lib_path, sch_path, reg_path, ai_path, club_path, exch_path]


if __name__ == "__main__":
    created = generate_all_sample_documents()
    print(f"Generated {len(created)} sample documents in {SAMPLE_DIR}")
    for p in created:
        print(" -", p.name, f"({p.stat().st_size} bytes)")
