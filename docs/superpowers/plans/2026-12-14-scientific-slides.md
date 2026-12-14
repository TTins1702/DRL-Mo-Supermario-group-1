# Scientific Presentation Slides Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Tạo bộ slide 14 trang chuẩn hội nghị (phong cách tối giản `NER-UET` + `scientific-slide-creator`) xuất đồng bộ cả `slides/Nhom1_MarioPPO_Slides.pdf` và `slides/Nhom1_MarioPPO_Slides.pptx`, đồng thời đóng gói vào `nhom-1.zip`.

**Architecture:** Tổ chức 4 tệp trong `slides/`: `build_slide_figures.py` sinh biểu đồ vector PDF + PNG 300 DPI trực tiếp từ `runs/` và ảnh công thức LaTeX cho PPTX; `slides.tex` định nghĩa 14 frame Beamer 16:9; `build_pptx.py` tạo 14 slide PowerPoint đồng bộ 1–1 với `slides.tex`; `build_slides.py` điều phối build cả 2 đầu ra và kiểm tra số trang tự động.

**Tech Stack:** Python 3, `matplotlib`, `python-pptx`, `Pillow`, `pymupdf`, `tectonic` (XeLaTeX Beamer).

**Spec:** `docs/superpowers/specs/2026-12-14-scientific-slides-design.md`

---

### Task 1: Viết `slides/build_slide_figures.py` và sinh toàn bộ hình + công thức cho slide

**Files:**
- Create: `slides/build_slide_figures.py`
- Output: `slides/figures/s04_wrapper_arch.{pdf,png}`, `s06_eq_*.png`, `s07_entropy_diagnosis.{pdf,png}`, `s09_curves_11_41.{pdf,png}`, `s10_curves_71_2stage.{pdf,png}`, `s11_ablation_gamma.{pdf,png}`, `s12_failures_and_5seed.{pdf,png}`

- [ ] **Step 1:** Implement `slides/build_slide_figures.py` đọc trực tiếp `runs/*/progress.csv`, `evals.csv`, `ket-qua-*.json` và `metadata_summary.json`, xuất `.pdf` (vector cho Beamer) + `.png` (300 DPI cho PPTX), cùng 4 ảnh công thức GAE & PPO sắc nét cho Slide 6 PPTX.
- [ ] **Step 2:** Chạy `python slides/build_slide_figures.py` và kiểm tra trực quan các hình PDF vừa sinh.

### Task 2: Viết `slides/slides.tex`, `slides/build_pptx.py` và `slides/build_slides.py`

**Files:**
- Create: `slides/slides.tex`
- Create: `slides/build_pptx.py`
- Create: `slides/build_slides.py`
- Output: `slides/Nhom1_MarioPPO_Slides.pdf`, `slides/Nhom1_MarioPPO_Slides.pptx`

- [ ] **Step 1:** Viết `slides/slides.tex` (14 slide Beamer 16:9, breadcrumb 5 phần, `accentblock`, `booktabs`, 3–4 ý ngắn/slide).
- [ ] **Step 2:** Viết `slides/build_pptx.py` đồng bộ 1–1 từng slide với `slides.tex` (nền trắng, không drop shadow, bảng booktabs chỉ kẻ ngang, công thức 300 DPI).
- [ ] **Step 3:** Viết `slides/build_slides.py` chạy build end-to-end, kiểm tra đủ `14` slide ở cả PDF và PPTX, đồng thời xuất ảnh preview để rà soát thị giác.

### Task 3: Kiểm tra trực quan từng slide, cập nhật `nhom-1.zip`, commit và push

- [ ] **Step 1:** Đọc toàn bộ 14 trang `slides/Nhom1_MarioPPO_Slides.pdf` và rà soát ảnh/cấu trúc `Nhom1_MarioPPO_Slides.pptx` để chỉnh sửa ngay nếu có tràn lề, chồng chữ hay lệch bố cục.
- [ ] **Step 2:** Chạy `pytest -q` trên WSL2 (nếu cần xác nhận 89/89), cập nhật lại `nhom-1.zip` (gồm đầy đủ code + `runs/` + `reports/` + `slides/`), commit và push lên `origin/main`.
