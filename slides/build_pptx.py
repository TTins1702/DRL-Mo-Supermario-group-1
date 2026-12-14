"""Generate an editable 16:9 PowerPoint deck (slides/Nhom1_MarioPPO_Slides.pptx)
synchronized 1-to-1 with slides/slides.tex (NER-UET minimalist academic style).
"""
from __future__ import annotations

from pathlib import Path

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
SLIDES_DIR = Path(__file__).resolve().parent
FIG_DIR = SLIDES_DIR / "figures"
OUTPUT_PPTX = SLIDES_DIR / "Nhom1_MarioPPO_Slides.pptx"

C_NAVY = RGBColor(0x0B, 0x53, 0x94)
C_VERMILION = RGBColor(0xC8, 0x4B, 0x00)
C_PLUM = RGBColor(0x8B, 0x3A, 0x75)
C_TEAL = RGBColor(0x0F, 0x76, 0x6E)
C_CRIMSON = RGBColor(0xB9, 0x1C, 0x1C)
C_INK = RGBColor(0x11, 0x18, 0x27)
C_MUTED = RGBColor(0x4B, 0x55, 0x63)
C_FAINT = RGBColor(0x9C, 0xA3, 0xAF)
C_HAIRLINE = RGBColor(0xD1, 0xD5, 0xDB)
C_ROWTINT = RGBColor(0xF1, 0xF5, 0xF9)
C_SOFTPANEL = RGBColor(0xF1, 0xF5, 0xF9)
C_SOFTORANGE = RGBColor(0xFF, 0xF7, 0xED)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)

FONT_NAME = "Arial"
MONO_FONT = "Consolas"
TOTAL_SLIDES = 14

BREADCRUMB_SECTIONS = [
    (1, "1. Bài toán"),
    (2, "2. Phương pháp"),
    (3, "3. Thực nghiệm"),
    (4, "4. Phân tích"),
    (5, "5. Kết luận"),
]


def _disable_shadow(shape) -> None:
    shape.shadow.inherit = False
    spPr = shape._element.spPr
    existing = spPr.find(qn("a:effectLst"))
    if existing is not None:
        spPr.remove(existing)
    etree.SubElement(spPr, qn("a:effectLst"))


def _add_hline(slide, left: float, top: float, width: float,
               color: RGBColor = C_HAIRLINE, height: float = 0.015) -> None:
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    bar.fill.solid()
    bar.fill.fore_color.rgb = color
    bar.line.fill.background()
    _disable_shadow(bar)


def _add_soft_panel(slide, left: float, top: float, width: float, height: float,
                    fill_col: RGBColor, accent_col: RGBColor | None = None) -> None:
    panel = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    panel.adjustments[0] = 0.04
    panel.fill.solid()
    panel.fill.fore_color.rgb = fill_col
    panel.line.color.rgb = RGBColor(0xE2, 0xE8, 0xF0)
    panel.line.width = Pt(0.75)
    _disable_shadow(panel)

    if accent_col is not None:
        bar = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, Inches(left), Inches(top + 0.12), Inches(0.055), Inches(height - 0.24)
        )
        bar.fill.solid()
        bar.fill.fore_color.rgb = accent_col
        bar.line.fill.background()
        _disable_shadow(bar)


def _set_cell_borders(cell, top: str | None = None, bottom: str | None = None,
                      top_w: int = 12700, bottom_w: int = 12700) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        existing = tcPr.find(qn(tag))
        if existing is not None:
            tcPr.remove(existing)
    for side in ("a:lnL", "a:lnR"):
        ln = etree.SubElement(tcPr, qn(side), w="0")
        etree.SubElement(ln, qn("a:noFill"))
    for side, col, width in (("a:lnT", top, top_w), ("a:lnB", bottom, bottom_w)):
        if col is None:
            ln = etree.SubElement(tcPr, qn(side), w="0")
            etree.SubElement(ln, qn("a:noFill"))
        else:
            ln = etree.SubElement(tcPr, qn(side), w=str(width), cap="flat", cmpd="sng", algn="ctr")
            sf = etree.SubElement(ln, qn("a:solidFill"))
            etree.SubElement(sf, qn("a:srgbClr"), val=col)


def _add_formatted_runs(p, text: str, font_size: int, color: RGBColor,
                        bold: bool = False, italic: bool = False, font_name: str = FONT_NAME) -> None:
    i = 0
    n = len(text)
    buf: list[str] = []

    def _flush(chunk: str, baseline: int = 0) -> None:
        if not chunk:
            return
        r = p.add_run()
        r.text = chunk
        r.font.name = font_name
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = color
        r.font.size = Pt(font_size)
        r._r.get_or_add_rPr().set("baseline", str(baseline))

    while i < n:
        if i + 1 < n and text[i] in ("_", "^") and text[i + 1] == "{":
            end = text.find("}", i + 2)
            if end != -1:
                _flush("".join(buf))
                buf.clear()
                baseline = -25000 if text[i] == "_" else 30000
                _flush(text[i + 2 : end], baseline=baseline)
                i = end + 1
                continue
        buf.append(text[i])
        i += 1
    _flush("".join(buf))


def _new_slide(prs: Presentation, title: str | None, slide_num: int, active_sec: int = 0):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = C_WHITE

    if title is not None:
        if active_sec > 0:
            bc = slide.shapes.add_textbox(Inches(0.6), Inches(0.14), Inches(12.1), Inches(0.28))
            p_bc = bc.text_frame.paragraphs[0]
            for idx, (sec_i, label) in enumerate(BREADCRUMB_SECTIONS):
                if idx > 0:
                    sep = p_bc.add_run()
                    sep.text = "  ·  "
                    sep.font.name = FONT_NAME
                    sep.font.size = Pt(10)
                    sep.font.color.rgb = C_HAIRLINE
                r = p_bc.add_run()
                r.text = label
                r.font.name = FONT_NAME
                r.font.size = Pt(10)
                r.font.bold = sec_i == active_sec
                r.font.color.rgb = C_NAVY if sec_i == active_sec else C_FAINT
            title_top = 0.40
            rule_top = 0.96
        else:
            title_top = 0.28
            rule_top = 0.88

        tb = slide.shapes.add_textbox(Inches(0.6), Inches(title_top), Inches(12.1), Inches(0.5))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        r = p.add_run()
        r.text = title
        r.font.name = FONT_NAME
        r.font.size = Pt(22)
        r.font.bold = True
        r.font.color.rgb = C_INK

        _add_hline(slide, 0.6, rule_top, 12.13, color=C_HAIRLINE, height=0.015)

        foot_l = slide.shapes.add_textbox(Inches(0.6), Inches(7.14), Inches(9.5), Inches(0.28))
        r_fl = foot_l.text_frame.paragraphs[0].add_run()
        r_fl.text = "Nhóm 1 · Đồ án Học tăng cường — Ngành Trí tuệ nhân tạo (UET-VNU)"
        r_fl.font.name = FONT_NAME
        r_fl.font.size = Pt(10)
        r_fl.font.color.rgb = C_FAINT

        foot_r = slide.shapes.add_textbox(Inches(10.5), Inches(7.14), Inches(2.23), Inches(0.28))
        p_fr = foot_r.text_frame.paragraphs[0]
        p_fr.alignment = PP_ALIGN.RIGHT
        r_fr = p_fr.add_run()
        r_fr.text = f"{slide_num} / {TOTAL_SLIDES}"
        r_fr.font.name = FONT_NAME
        r_fr.font.size = Pt(10)
        r_fr.font.color.rgb = C_MUTED
    return slide


def _add_accent_block(slide, left: float, top: float, width: float, height: float,
                      accent_color: RGBColor,
                      lines: list[tuple[str, bool, RGBColor, int, bool]],
                      space_after: int = 5) -> None:
    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(left), Inches(top + 0.04), Inches(0.055), Inches(height - 0.08)
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent_color
    bar.line.fill.background()
    _disable_shadow(bar)

    tb = slide.shapes.add_textbox(Inches(left + 0.18), Inches(top), Inches(width - 0.18), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for idx, (text, bold, color, size, italic) in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        _add_formatted_runs(p, text, size, color, bold=bold, italic=italic)


def _add_bullets(slide, left: float, top: float, width: float, height: float,
                 items: list[tuple[str, str]], font_size: int = 13, space_after: int = 6) -> None:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for idx, (head, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        r0 = p.add_run()
        r0.text = "▪  "
        r0.font.name = FONT_NAME
        r0.font.bold = True
        r0.font.color.rgb = C_NAVY
        r0.font.size = Pt(font_size - 1)
        if head:
            r1 = p.add_run()
            r1.text = head + " "
            r1.font.name = FONT_NAME
            r1.font.bold = True
            r1.font.color.rgb = C_INK
            r1.font.size = Pt(font_size)
        _add_formatted_runs(p, body, font_size, C_INK, bold=False)


def _add_booktabs_table(
    slide, left: float, top: float, width: float, height: float,
    headers: list[str], rows: list[list[str]], col_widths: list[float],
    alignments: list[PP_ALIGN], font_size: int = 11,
    highlight_rows: set[int] | None = None,
    cell_colors: dict[tuple[int, int], tuple[RGBColor, bool]] | None = None,
    row_height: float | None = None,
) -> None:
    highlight_rows = highlight_rows or set()
    cell_colors = cell_colors or {}
    n_rows = len(rows) + 1
    n_cols = len(headers)
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = shape.table
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw)
    if row_height is not None:
        for ri in range(n_rows):
            tbl.rows[ri].height = Inches(row_height)

    for ci, h_txt in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.fill.background()
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.06)
        cell.margin_right = Inches(0.06)
        cell.margin_top = Inches(0.03)
        cell.margin_bottom = Inches(0.03)
        _set_cell_borders(cell, top="111827", bottom="111827", top_w=19050, bottom_w=12700)
        p = cell.text_frame.paragraphs[0]
        p.alignment = alignments[ci]
        _add_formatted_runs(p, h_txt, font_size, C_INK, bold=True)

    for ri, row in enumerate(rows, start=1):
        is_last = ri == len(rows)
        is_hl = (ri - 1) in highlight_rows
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            if is_hl:
                cell.fill.solid()
                cell.fill.fore_color.rgb = C_ROWTINT
            else:
                cell.fill.background()
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.06)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.03)
            cell.margin_bottom = Inches(0.03)
            bottom_col = "111827" if is_last else None
            bottom_w = 19050 if is_last else 0
            _set_cell_borders(cell, top=None, bottom=bottom_col, bottom_w=bottom_w)
            p = cell.text_frame.paragraphs[0]
            p.alignment = alignments[ci]
            col, is_bold = cell_colors.get((ri - 1, ci), (C_INK, is_hl))
            _add_formatted_runs(p, val, font_size, col, bold=is_bold)


def _add_picture_fit(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float, center_in_w: float | None = None) -> None:
    with Image.open(img_path) as im:
        px_w, px_h = im.size
    ratio = px_w / px_h
    w = max_w
    h = w / ratio
    if h > max_h:
        h = max_h
        w = h * ratio
    x = left + (center_in_w - w) / 2.0 if center_in_w else left
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(top), width=Inches(w), height=Inches(h))


def build_pptx(output_path: Path = OUTPUT_PPTX) -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # ------------------------------------------------------------------
    # Slide 1: Title Slide
    # ------------------------------------------------------------------
    s1 = _new_slide(prs, None, 1, active_sec=0)
    tb = s1.shapes.add_textbox(Inches(0.85), Inches(1.15), Inches(11.6), Inches(0.4))
    r = tb.text_frame.paragraphs[0].add_run()
    r.text = "ĐỒ ÁN HỌC TĂNG CƯỜNG (HK1, 2026–2027) · NGÀNH TRÍ TUỆ NHÂN TẠO"
    r.font.name, r.font.size, r.font.bold, r.font.color.rgb = FONT_NAME, Pt(12), True, C_NAVY

    tb = s1.shapes.add_textbox(Inches(0.85), Inches(1.75), Inches(11.6), Inches(2.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.line_spacing = 1.18
    r = p.add_run()
    r.text = "Tối ưu hóa Chính sách Cắt ngưỡng kết hợp\nHọc chuyển giao & Điều tiết Entropy Hai pha\nChinh phục Super Mario Bros từ Điểm ảnh"
    r.font.name, r.font.size, r.font.bold, r.font.color.rgb = FONT_NAME, Pt(27), True, C_INK

    tb = s1.shapes.add_textbox(Inches(0.85), Inches(4.05), Inches(11.6), Inches(0.45))
    p = tb.text_frame.paragraphs[0]
    for txt, col, bld in [
        ("Tự cài đặt ", C_MUTED, False),
        ("Actor–Critic PPO", C_NAVY, True),
        (" từ đầu trên mo-supermario-v0 (", C_MUTED, False),
        ("1-1", C_TEAL, True),
        (", ", C_MUTED, False),
        ("4-1", C_TEAL, True),
        (", ", C_MUTED, False),
        ("7-1", C_VERMILION, True),
        (")", C_MUTED, False),
    ]:
        rn = p.add_run()
        rn.text, rn.font.name, rn.font.size, rn.font.bold, rn.font.color.rgb = txt, FONT_NAME, Pt(15), bld, col

    _add_hline(s1, 0.85, 4.78, 11.6, color=C_NAVY, height=0.025)

    tb = s1.shapes.add_textbox(Inches(0.85), Inches(5.08), Inches(11.6), Inches(0.4))
    p = tb.text_frame.paragraphs[0]
    for txt, col, bld in [("Nhóm 1", C_INK, True), (" — Trường Đại học Công nghệ, ĐHQGHN (UET-VNU)", C_MUTED, False)]:
        rn = p.add_run()
        rn.text, rn.font.name, rn.font.size, rn.font.bold, rn.font.color.rgb = txt, FONT_NAME, Pt(14), bld, col

    tb = s1.shapes.add_textbox(Inches(0.85), Inches(5.55), Inches(11.6), Inches(0.45))
    p = tb.text_frame.paragraphs[0]
    members = [("Trần Trung Tín", "24022465"), ("Đào Văn Việt", "24022489"), ("Lưu Uyên Sơn", "24022441"), ("Trần Đức Quang", "24022435")]
    for idx, (nm, sid) in enumerate(members):
        if idx > 0:
            sp = p.add_run()
            sp.text, sp.font.name, sp.font.size, sp.font.color.rgb = "  ·  ", FONT_NAME, Pt(11), C_MUTED
        r1 = p.add_run()
        r1.text, r1.font.name, r1.font.size, r1.font.bold, r1.font.color.rgb = nm + " ", FONT_NAME, Pt(11), True, C_INK
        r2 = p.add_run()
        r2.text, r2.font.name, r2.font.size, r2.font.color.rgb = f"({sid})", MONO_FONT, Pt(10.5), C_MUTED

    # ------------------------------------------------------------------
    # Slide 2: Overview Outline
    # ------------------------------------------------------------------
    s2 = _new_slide(prs, "Mục lục Tổng quan — Mạch Lập luận (10 phút)", 2, active_sec=0)
    _add_booktabs_table(
        s2, 0.75, 1.45, 11.83, 4.9,
        ["Mục", "Nội dung chính", "Vai trò trong mạch lập luận"],
        [
            ["01", "Bài toán & Tiền xử lý", "Mô hình hóa MDP từ điểm ảnh & cô lập mẹo eval_mode=False"],
            ["02", "Phương pháp & Chẩn đoán", "Nature-CNN, GAE/PPO-Clip & giải mã phình ngược entropy"],
            ["03", "Thực nghiệm (RQ1–RQ3)", "Hiệu năng chuẩn, học chuyển giao, nén entropy 2 pha & Ablation γ"],
            ["04", "Phân tích Thất bại (RQ4)", "Giải phẫu điểm chết theo x_{pos} & kiểm chứng 5 seed độc lập"],
            ["05", "Giới hạn, Kết luận & Demo", "Điều kiện biên, phân công nhóm & chiếu video --seed 2026"],
        ],
        [0.9, 3.85, 7.08],
        [PP_ALIGN.CENTER, PP_ALIGN.LEFT, PP_ALIGN.LEFT],
        font_size=13,
        cell_colors={(i, 0): (C_NAVY, True) for i in range(5)} | {(i, 1): (C_INK, True) for i in range(5)} | {(i, 2): (C_MUTED, False) for i in range(5)},
        row_height=0.82,
    )

    # ------------------------------------------------------------------
    # Slide 3: Problem Formulation & Eval Protocol
    # ------------------------------------------------------------------
    s3 = _new_slide(prs, "Bài toán mo-supermario-v0 & Giao thức Chấm chuẩn", 3, active_sec=1)
    _add_accent_block(
        s3, 0.65, 1.35, 6.2, 4.9, C_NAVY,
        [
            ("Đầu vào, Hành động & Phần thưởng 5 chiều", True, C_NAVY, 15, False),
            ("▪  Quan sát POMDP: Ảnh RGB 240×256×3 → xếp chồng 4 khung xám 84×84 khôi phục vận tốc.", False, C_INK, 13, False),
            ("▪  Hành động simple: |A| = 7 tổ hợp nút bấm rời rạc.", False, C_INK, 13, False),
            ("▪  Véc-tơ thưởng r_{t} ∈ ℝ^{5}: (r_{x}, r_{time}, r_{death}, r_{coin}, r_{enemy}) với trọng số w = [1.0, 1.0, 2.0, 0.05, 0.05].", False, C_INK, 13, False),
        ],
        space_after=10,
    )
    _add_booktabs_table(
        s3, 7.15, 1.35, 5.55, 2.55,
        ["Hạng mục", "Ngân sách", "Chuẩn đạt"],
        [
            ["A. Kiểm thử pytest (30đ)", "Tuần 1", "100% public"],
            ["B. Màn bắt buộc 1-1 (25đ)", "2–5M", "flag_rate ≥ 0.80"],
            ["C. Màn thưởng 4-1 (15đ)", "≤ 10M", "flag_rate ≥ 0.80"],
            ["+. Ngoài DS 7-1 (+10đ)", "≤ 10M", "flag_rate ≥ 0.80"],
        ],
        [2.45, 1.25, 1.85],
        [PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER],
        font_size=11,
        cell_colors={(i, 0): (C_INK, True) for i in range(4)},
        row_height=0.46,
    )
    _add_accent_block(
        s3, 7.15, 4.35, 5.55, 1.75, C_VERMILION,
        [
            ("Ràng buộc Giao thức --seed 2026", True, C_VERMILION, 14, False),
            ("• 20 lượt ngẫu nhiên n_{i} ∈ {0..30} bước NOOP khởi đầu.", False, C_INK, 12, False),
            ("• Lấy mẫu ngẫu nhiên (không argmax), tắt mọi mẹo học.", False, C_INK, 12, False),
        ],
        space_after=6,
    )

    # ------------------------------------------------------------------
    # Slide 4: 3 Challenges & Wrapper Isolation
    # ------------------------------------------------------------------
    s4 = _new_slide(prs, "3 Thách thức Tự thân & Kiến trúc Chuỗi Wrapper", 4, active_sec=1)
    _add_picture_fit(s4, FIG_DIR / "s04_wrapper_arch.png", 0.65, 1.12, 12.0, 3.65, center_in_w=12.03)
    _add_bullets(
        s4, 0.7, 4.92, 11.9, 2.05,
        [
            ("Nhấp nháy NES & Thưa tín hiệu:", "FrameSkip(4) lấy max 2 khung cuối; NoProgressTruncation cắt kẹt sớm, MarioRewardShaping thưởng cờ trước ScalarizeReward."),
            ("Tuân thủ Quy định 3.5:", "Toàn bộ mẹo học & NormalizeReward (sau RecordEpisodeStatistics) cô lập trong if not eval_mode:."),
            ("Xử lý lỗi đa nền tảng:", "Tự chọn \"spawn\" trên Windows; cố định NumPy 1.26.4; tách init_ckpt khỏi resume."),
        ],
        font_size=12, space_after=6,
    )

    # ------------------------------------------------------------------
    # Slide 5: Nature-CNN & pytest
    # ------------------------------------------------------------------
    s5 = _new_slide(prs, "Mạng ActorCritic (Nature-CNN) & Kiểm thử pytest", 5, active_sec=2)
    _add_accent_block(
        s5, 0.65, 1.35, 5.4, 5.1, C_NAVY,
        [
            ("Thiết kế Mạng & Độ phức tạp", True, C_NAVY, 15, False),
            ("▪  Đầu vào thuần điểm ảnh: s_{t}/255 ∈ [0, 1]^{4×84×84} (không đọc RAM / info).", False, C_INK, 12.5, False),
            ("▪  Tham số gọn (1.688M): CNN+FC 1.684M + Actor 3,591 + Critic 513 (≈ 6.44 MB FP32).", False, C_INK, 12.5, False),
            ("▪  Khởi tạo trực giao: Thân √2, Critic 1.0, Actor 0.01 ⇒ chính sách đầu đều (H_{0} ≈ ln 7 ≈ 1.946).", False, C_INK, 12.5, False),
        ],
        space_after=9,
    )
    _add_booktabs_table(
        s5, 6.25, 1.35, 6.48, 4.8,
        ["Tệp kiểm thử", "Phạm vi kiểm tra", "Đạt", "Mục A"],
        [
            ["test_wrappers.py", "FrameSkip, GrayResize, Scalarize", "43 / 43", "6 / 6đ"],
            ["test_model.py", "Shape, khởi tạo đều <0.05, grad", "6 / 6", "6 / 6đ"],
            ["test_gae.py", "terminated vs. truncated", "9 / 9", "9 / 9đ"],
            ["test_ppo.py", "L^{CLIP}, L^{VF}, KL, ppo_update", "10 / 10", "9 / 9đ"],
            ["test_pipeline.py", "Train + init_ckpt/resume + eval", "6 / 6", "Tích hợp"],
            ["Mở rộng (2 tệp)", "YAML, W&B, biểu đồ báo cáo", "15 / 15", "Mở rộng"],
            ["Tổng (pytest -q)", "100% vượt qua (23.9 s)", "89 / 89", "30 / 30đ"],
        ],
        [1.75, 2.75, 0.95, 1.03],
        [PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER],
        font_size=11,
        highlight_rows={6},
        cell_colors={(6, 0): (C_TEAL, True), (6, 1): (C_INK, True), (6, 2): (C_TEAL, True), (6, 3): (C_TEAL, True)},
        row_height=0.55,
    )

    # ------------------------------------------------------------------
    # Slide 6: GAE & PPO-Clip Mathematics
    # ------------------------------------------------------------------
    s6 = _new_slide(prs, "Toán học GAE (Tách terminated/truncated) & PPO-Clip", 6, active_sec=2)
    _add_soft_panel(s6, 0.65, 1.25, 5.85, 4.75, C_SOFTPANEL, C_NAVY)
    tb = s6.shapes.add_textbox(Inches(0.85), Inches(1.38), Inches(5.45), Inches(0.4))
    r = tb.text_frame.paragraphs[0].add_run()
    r.text, r.font.name, r.font.size, r.font.bold, r.font.color.rgb = "1. Ước lượng Lợi thế GAE (ppo.py)", FONT_NAME, Pt(14), True, C_NAVY
    _add_picture_fit(s6, FIG_DIR / "s06_eq_gae_td.png", 0.85, 1.92, 5.45, 0.68, center_in_w=5.45)
    _add_picture_fit(s6, FIG_DIR / "s06_eq_gae_adv.png", 0.85, 2.66, 5.45, 0.68, center_in_w=5.45)
    _add_hline(s6, 0.85, 3.60, 5.45)
    _add_bullets(
        s6, 0.85, 3.78, 5.45, 2.0,
        [
            ("d_{t}=1 (terminated):", "tương lai bằng 0."),
            ("c_{t}=1 (truncated):", "bootstrap V_{final,t} qua δ_{t}, ngắt truy hồi A_{t+1} bằng (1 - c_{t}) = 0."),
        ],
        font_size=12, space_after=8,
    )

    _add_soft_panel(s6, 6.80, 1.25, 5.88, 4.75, C_SOFTORANGE, C_VERMILION)
    tb = s6.shapes.add_textbox(Inches(7.00), Inches(1.38), Inches(5.48), Inches(0.4))
    r = tb.text_frame.paragraphs[0].add_run()
    r.text, r.font.name, r.font.size, r.font.bold, r.font.color.rgb = "2. Mục tiêu Cắt ngưỡng PPO-Clip", FONT_NAME, Pt(14), True, C_VERMILION
    _add_picture_fit(s6, FIG_DIR / "s06_eq_ppo_ratio.png", 7.00, 1.92, 5.48, 0.68, center_in_w=5.48)
    _add_picture_fit(s6, FIG_DIR / "s06_eq_ppo_loss.png", 6.92, 2.66, 5.64, 0.72, center_in_w=5.64)
    _add_hline(s6, 7.00, 3.60, 5.48)
    _add_bullets(
        s6, 7.00, 3.78, 5.48, 2.0,
        [
            ("Chuẩn hóa lợi thế:", "theo std(unbiased=False) trên từng mini-batch."),
            ("Ổn định cập nhật:", "cắt chuẩn gradient tại 0.5; dừng sớm epoch nếu approx_kl > target_kl."),
        ],
        font_size=12, space_after=8,
    )

    tb = s6.shapes.add_textbox(Inches(0.65), Inches(6.28), Inches(12.0), Inches(0.45))
    p = tb.text_frame.paragraphs[0]
    r1 = p.add_run()
    r1.text, r1.font.name, r1.font.size, r1.font.bold, r1.font.color.rgb = "Cơ chế trọng yếu: ", FONT_NAME, Pt(13), True, C_NAVY
    _add_formatted_runs(p, "Số hạng -c_{2} H(π_{θ}) khuyến khích khám phá đầu kỳ, nhưng cần điều tiết đúng lúc khi lr → 0.", 13, C_INK)

    # ------------------------------------------------------------------
    # Slide 7: Entropy Swell Diagnosis
    # ------------------------------------------------------------------
    s7 = _new_slide(prs, "Chẩn đoán Phình ngược Entropy & Chiến lược Hai pha", 7, active_sec=2)
    _add_picture_fit(s7, FIG_DIR / "s07_entropy_diagnosis.png", 0.65, 1.12, 12.0, 3.65, center_in_w=12.03)
    _add_bullets(
        s7, 0.7, 4.92, 11.9, 2.05,
        [
            ("Nguyên nhân gốc (5.54M → 8M):", "Khi lr < 5×10^{-5}, cập nhật lợi thế yếu dần ⇒ -0.01 H(π_{θ}) kéo entropy phình ngược 0.570 → 0.753."),
            ("Hệ quả chấm chuẩn:", "Chính sách argmax đạt 0.85 nhưng lấy mẫu ngẫu nhiên --seed 2026 tụt xuống 0.70."),
            ("Giải pháp hai pha:", "Pha 2 hạ c_{2}: 0.01 → 0.002, lr=6×10^{-5}, target_kl=0.015 ⇒ nén H → 0.517, nâng 7-1 lên 0.80."),
        ],
        font_size=12, space_after=6,
    )

    # ------------------------------------------------------------------
    # Slide 8: RQ1 Official Results & Compute
    # ------------------------------------------------------------------
    s8 = _new_slide(prs, "Kiểm chứng RQ1: Thiết lập, Tốc độ SPS & Kết quả Chuẩn", 8, active_sec=3)
    _add_booktabs_table(
        s8, 0.65, 1.25, 12.03, 2.95,
        ["Nhánh nộp (--seed 2026)", "Khởi tạo", "γ", "Tổng bước", "SPS (↑)", "Đạt 0.8 (↓)", "Flag (↑)"],
        [
            ["1-1_seed1 (Bắt buộc)", "Từ đầu", "0.90", "4.00M", "128.0", "0.75M", "1.00 (20/20)"],
            ["4-1_seed1 (Thưởng DS)", "Transfer 1-1", "0.95", "6.00M", "305.2", "0.52M", "1.00 (20/20)"],
            ["7-1_seed1 (Pha 1)", "Transfer 1-1", "0.95", "8.00M", "217.7", "4.74M", "0.70 (14/20)"],
            ["7-1_stage2 (Nộp)", "Pha 1 (8M)", "0.95", "9.51M", "183.1", "Duy trì >0.8", "0.80 (16/20)"],
        ],
        [3.15, 1.65, 0.80, 1.40, 1.15, 1.68, 2.20],
        [PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER],
        font_size=12,
        highlight_rows={3},
        cell_colors={
            (0, 6): (C_TEAL, True),
            (1, 4): (C_INK, True), (1, 5): (C_INK, True), (1, 6): (C_TEAL, True),
            (2, 6): (C_VERMILION, False),
            (3, 0): (C_NAVY, True), (3, 3): (C_INK, True), (3, 6): (C_NAVY, True),
        },
        row_height=0.56,
    )
    _add_bullets(
        s8, 0.7, 4.48, 11.9, 2.35,
        [
            ("Nút cổ chai giả lập CPU:", "GPU T4 chỉ tăng tốc 1.51× so với CPU thuần (124.5 vs. 82.5 SPS); song song N=16 đẩy lên 305.2 SPS."),
            ("Hiệu ứng cộng hưởng Transfer:", "4-1 dài hơn 1-1 (x_{cờ}=3,593) nhưng đạt mốc 0.80 sớm hơn 31% (0.52M vs. 0.75M)."),
            ("Tổng kết ngân sách:", "Cả 3 màn nộp đều ≤ 10M bước (SHA256 xác minh cùng checkpoint 1-1) và đạt tối đa 80/70đ phần thực thi."),
        ],
        font_size=12.5, space_after=8,
    )

    # ------------------------------------------------------------------
    # Slide 9: RQ2 Curves 1-1 vs 4-1
    # ------------------------------------------------------------------
    s9 = _new_slide(prs, "Kiểm chứng RQ2: Động học 1-1 (Từ đầu) vs. 4-1 (Transfer)", 9, active_sec=3)
    _add_picture_fit(s9, FIG_DIR / "s09_curves_11_41.png", 0.7, 1.12, 11.9, 4.15, center_in_w=11.93)
    _add_bullets(
        s9, 0.75, 5.42, 11.8, 1.5,
        [
            ("Trên 1-1 (từ đầu):", "Entropy giảm mượt 1.94 → 0.58 (không sụp đổ); approx_kl ≈ 0.0063 và clipfrac ≈ 6.8% giữ vùng tin cậy ổn định."),
            ("Trên 4-1 (Transfer):", "Kế thừa bộ lọc CNN đưa H_{0} = 0.66, khóa quỹ đạo 20/20 lượt chuẩn ở đúng 305 bước/lượt (H → 0.41)."),
        ],
        font_size=12, space_after=6,
    )

    # ------------------------------------------------------------------
    # Slide 10: RQ2 Curves 7-1 Two-Stage
    # ------------------------------------------------------------------
    s10 = _new_slide(prs, "Kiểm chứng RQ2: Chuyển pha Nén Entropy trên 7-1 (2 Pha)", 10, active_sec=3)
    _add_picture_fit(s10, FIG_DIR / "s10_curves_71_2stage.png", 0.65, 1.12, 12.0, 4.15, center_in_w=12.03)
    _add_bullets(
        s10, 0.75, 5.42, 11.8, 1.5,
        [
            ("Bước chuyển tại mốc 8.0M:", "Hạ c_{2}: 0.01 → 0.002 giúp entropy rơi thẳng xuống 0.517, approx_kl tái kích hoạt an toàn (≈ 0.004)."),
            ("Cải thiện đồng bộ:", "flag_rate tập huấn luyện bứt phá từ ~0.82 lên 0.89–0.92, đẩy ep_return lên 97.9 và x_{pos} → 2,688."),
        ],
        font_size=12, space_after=6,
    )

    # ------------------------------------------------------------------
    # Slide 11: RQ3 Ablation gamma=0.90 vs 0.99
    # ------------------------------------------------------------------
    s11 = _new_slide(prs, "Kiểm chứng RQ3: Ablation 2 Seed (γ=0.90 vs. γ=0.99)", 11, active_sec=3)
    _add_picture_fit(s11, FIG_DIR / "s11_ablation_gamma.png", 0.65, 1.10, 12.0, 3.20, center_in_w=12.03)
    _add_booktabs_table(
        s11, 0.75, 4.45, 11.83, 1.55,
        ["Cấu hình (1-1, 3M, n=2 seed)", "Flag @ 0.5M", "Bước đạt 0.8", "L^{VF} cuối", "Mean Eval"],
        [
            ["γ = 0.90 (H_{eff} ≈ 10 bước)", "0.39 ± 0.04", "0.78M (sớm hơn 31%)", "0.054", "0.975 (1.00 / 0.95)"],
            ["γ = 0.99 (H_{eff} ≈ 100 bước)", "0.16 ± 0.13", "1.13M", "0.002", "1.000 (1.00 / 1.00)"],
        ],
        [3.35, 1.85, 2.45, 1.58, 2.60],
        [PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER],
        font_size=11.5,
        cell_colors={(0, 1): (C_NAVY, True), (0, 2): (C_NAVY, True), (1, 3): (C_TEAL, True), (1, 4): (C_TEAL, True)},
        row_height=0.48,
    )
    tb = s11.shapes.add_textbox(Inches(0.75), Inches(6.25), Inches(11.8), Inches(0.45))
    p = tb.text_frame.paragraphs[0]
    r1 = p.add_run()
    r1.text, r1.font.name, r1.font.size, r1.font.bold, r1.font.color.rgb = "Hệ quả thiết kế: ", FONT_NAME, Pt(12.5), True, C_NAVY
    _add_formatted_runs(p, "Đánh đổi tốc độ đầu kỳ (γ=0.90) vs. độ ổn định cuối kỳ (γ=0.99) ⇒ chọn γ = 0.95 cho các màn dài 4-1, 7-1.", 12.5, C_INK)

    # ------------------------------------------------------------------
    # Slide 12: RQ4 Failure X-Position & 5-Seed Generalization
    # ------------------------------------------------------------------
    s12 = _new_slide(prs, "Kiểm chứng RQ4: Giải phẫu Điểm chết & Kiểm chứng 5 Seed", 12, active_sec=4)
    _add_picture_fit(s12, FIG_DIR / "s12_failures_and_5seed.png", 0.65, 1.12, 12.0, 3.72, center_in_w=12.03)
    _add_bullets(
        s12, 0.7, 4.98, 11.9, 1.95,
        [
            ("Xóa bỏ điểm nghẽn chính:", "Pha 2 trên 7-1 đạt 0/20 lượt chết tại bệ pháo (1,388) và Hammer Bros (2,180); 1-1 và 4-1 sạch điểm chết (20/20)."),
            ("Giải thích 4 lượt rớt của 7-1:", "2 lượt đồng pha tại x=867 (noop_steps=19) + 2 lượt nhiễu lấy mẫu ngẫu nhiên (x=366, 1925 ở noop=11)."),
            ("Không khớp quá mức một seed:", "Trung bình 5 seed độc lập (2027–2031) tăng 0.820 ± 0.112 → 0.860 ± 0.058 (giảm gần một nửa độ lệch chuẩn)."),
        ],
        font_size=12, space_after=6,
    )

    # ------------------------------------------------------------------
    # Slide 13: Limitations, Future Work, Team & Demo
    # ------------------------------------------------------------------
    s13 = _new_slide(prs, "Giới hạn, Hướng Phát triển & Chuẩn bị Demo Video", 13, active_sec=5)
    _add_accent_block(
        s13, 0.65, 1.35, 5.75, 4.1, C_MUTED,
        [
            ("Giới hạn hiện tại", True, C_INK, 15, False),
            ("▪  Thiếu bộ nhớ dài hạn: Cửa sổ 4 khung (≈ 0.27 s) khó chủ động chờ pha đạn khi noop=19.", False, C_INK, 12.5, False),
            ("▪  Độ phân giải 84×84: Búa bay nhỏ bị nhòe biên, giới hạn trần quanh 86–88%.", False, C_INK, 12.5, False),
            ("▪  Chi phí giả lập CPU: Tốn 5–13 h/lần chạy, mới khảo sát sâu 2 seed cho Ablation γ.", False, C_INK, 12.5, False),
        ],
        space_after=8,
    )
    _add_accent_block(
        s13, 6.80, 1.35, 5.88, 4.1, C_TEAL,
        [
            ("Hướng phát triển & Phân công", True, C_TEAL, 15, False),
            ("▪  Cải tiến kiến trúc: Tích hợp RNN/LSTM sau Nature-CNN và lịch suy giảm c_{2} liên tục theo lr.", False, C_INK, 12.5, False),
            ("▪  Đóng góp Nhóm 1: Việt (Wrappers, Ablation γ), Sơn (Model, Phân tích lỗi), Quang (GAE/PPO, Màn 7-1), Tín (Hạ tầng, Màn 1-1, Báo cáo & Slide).", False, C_INK, 12.5, False),
        ],
        space_after=10,
    )
    _add_hline(s13, 0.65, 5.75, 12.03)
    tb = s13.shapes.add_textbox(Inches(0.65), Inches(5.96), Inches(12.03), Inches(0.55))
    p = tb.text_frame.paragraphs[0]
    r1 = p.add_run()
    r1.text, r1.font.name, r1.font.size, r1.font.bold, r1.font.color.rgb = "Chuyển sang Demo Chuẩn (--episodes 20 --seed 2026):  ", FONT_NAME, Pt(13), True, C_NAVY
    _add_formatted_runs(p, "Video 1-1.mp4 (1.00)  ·  4-1.mp4 (1.00)  ·  7-1.mp4 (0.80).", 13, C_INK, bold=True)

    # ------------------------------------------------------------------
    # Slide 14: Closing Slide
    # ------------------------------------------------------------------
    s14 = _new_slide(prs, None, 14, active_sec=0)
    tb = s14.shapes.add_textbox(Inches(0.8), Inches(2.25), Inches(11.73), Inches(0.8))
    p = tb.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text, r.font.name, r.font.size, r.font.bold, r.font.color.rgb = "Cảm ơn Thầy/Cô và các bạn đã lắng nghe!", FONT_NAME, Pt(28), True, C_INK

    tb = s14.shapes.add_textbox(Inches(0.8), Inches(3.22), Inches(11.73), Inches(0.55))
    p = tb.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text, r.font.name, r.font.size, r.font.color.rgb = "Mời Hội đồng đặt câu hỏi (Q&A)", FONT_NAME, Pt(18), C_NAVY

    _add_hline(s14, 1.35, 4.45, 10.63)

    tb = s14.shapes.add_textbox(Inches(0.8), Inches(4.78), Inches(11.73), Inches(0.4))
    p = tb.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text, r.font.name, r.font.size, r.font.bold, r.font.color.rgb = "Nhóm 1 — Trần Trung Tín · Đào Văn Việt · Lưu Uyên Sơn · Trần Đức Quang", FONT_NAME, Pt(12.5), True, C_INK

    tb = s14.shapes.add_textbox(Inches(0.8), Inches(5.20), Inches(11.73), Inches(0.35))
    p = tb.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text, r.font.name, r.font.size, r.font.color.rgb = "reports/bao-cao-nhom-1.pdf  ·  slides/Nhom1_MarioPPO_Slides.{pdf,pptx}  ·  nhom-1.zip", MONO_FONT, Pt(11), C_MUTED

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(output_path)
    return output_path


if __name__ == "__main__":
    out = build_pptx()
    print(f"[build_pptx] Saved {out} ({out.stat().st_size / 1024:.1f} KB)")
