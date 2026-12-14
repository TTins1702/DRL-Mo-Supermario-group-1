# UET & Scientific Paper Report Restructure Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Tái cấu trúc báo cáo đồ án cuối kỳ sang quy chuẩn học thuật UET kết hợp nguyên tắc trình bày khoa học `research-paper-writer` trong giới hạn cứng `≤ 8 trang` PDF.

**Architecture:** Cập nhật script sinh hình vector `reports/figures/scripts/plot_paper_figures.py` để chuẩn hóa luồng wrapper thật theo `mario_ppo/env.py` trên Hình 2 và tách bạch trực quan màu/nhãn giữa quá trình học/Pha 1 với kết quả chấm chuẩn `--seed 2026` của checkpoint nộp trên Hình 7. Đồng thời tái tổ chức `reports/bao-cao-nhom-1.tex` với tiêu đầu UET, Tóm tắt 5 câu + Từ khóa, Mở đầu hình phễu ngược ở Trang 1, Hình 1 Teaser ở đầu Trang 2, 4 câu hỏi nghiên cứu `RQ1–RQ4` đúng thứ tự tăng dần, giải thích đầy đủ 4 điểm thất bại trên `7-1`, và danh mục Tài liệu tham khảo chuẩn Phụ lục 04 UET, biên dịch bằng `tectonic`.

**Tech Stack:** Python 3 (`matplotlib`, `numpy`), XeTeX / `tectonic` (`fontspec`, `Times New Roman`, `booktabs`), `pytest`.

**Spec:** `docs/superpowers/specs/2026-12-14-uet-report-restructure-design.md`

## Global Constraints

- Tổng số trang file `reports/bao-cao-nhom-1.pdf` bắt buộc `≤ 8 trang` (không dùng `\vspace` âm hay ép nhỏ font/lề gian lận).
- Thông tin tiêu đầu UET: `ĐẠI HỌC QUỐC GIA HÀ NỘI — TRƯỜNG ĐẠI HỌC CÔNG NGHỆ`, `Ngành: Trí tuệ nhân tạo`, không ghi GVHD; 4 thành viên Nhóm 1: `Trần Trung Tín (24022465)`, `Đào Văn Việt (24022489)`, `Lưu Uyên Sơn (24022441)`, `Trần Đức Quang (24022435)`.
- Bảo toàn 100% số liệu thực nghiệm thật từ `runs/` và bảng phân công mới nhất của 4 thành viên; không chạm vào mã nguồn `mario_ppo/` hay `runs/`.
- Tất cả hình phải là vector PDF (`pdf.fonttype = 42`), bảng màu mù màu Okabe-Ito nhất quán, chữ tối thiểu tương đương 8 pt, không chồng chữ/cắt nhãn.

## Review Focus

- Chồng lấp nhãn hoặc cắt viền trong Hình 2 mới (khi tách `MarioRewardShaping` trước `ScalarizeReward` và `NormalizeReward` sau `RecordEpisodeStatistics`) và Hình 7 mới (khi tách 2 nhóm phân bố tọa độ cuối lượt).
- Tràn quá 8 trang hoặc xuất hiện trang 9 chỉ có vài dòng lẻ sau khi thêm mục Mở đầu hình phễu ngược và mục Tài liệu tham khảo.
- Lệch tham chiếu hình/bảng (`Hình 1..7`, `Bảng 1..6`, trích dẫn `[1]..[6]`) hoặc sót nhãn `??` trong file PDF biên dịch bởi `tectonic`.
- Lệch thứ tự câu hỏi nghiên cứu (`RQ1 -> RQ2 -> RQ3 -> RQ4`) giữa phần khai báo đầu Mục 2 và tiêu đề các Mục 2, 3, 4, 5.
- Bất kỳ ảnh hưởng ngoài ý muốn nào lên bộ kiểm thử hiện có `pytest -q` (phải giữ nguyên 89/89 passed).

---

### Task 1: Nâng cấp `plot_paper_figures.py` và kiểm tra trực quan toàn bộ 7 hình PDF

**Files:**
- Modify: `reports/figures/scripts/plot_paper_figures.py`
- Output: `reports/figures/fig1_teaser.pdf`, `reports/figures/fig2_architecture.pdf`, `reports/figures/fig3_curves_1-1.pdf`, `reports/figures/fig4_curves_4-1.pdf`, `reports/figures/fig5_curves_7-1.pdf`, `reports/figures/fig6_ablation_gamma.pdf`, `reports/figures/fig7_failures.pdf`

**Interfaces:**
- Consumes: `runs/*/progress.csv`, `runs/*/evals.csv`, `runs/*/ket-qua-*.json`
- Produces: 7 vector PDF figures in `reports/figures/`

- [ ] **Step 1: Cập nhật `make_fig2_architecture()` phản ánh chính xác thứ tự chuỗi wrapper trong `mario_ppo/env.py`**
  - Tách rõ luồng thực thi từ trái sang phải:
    1. `1. Môi trường NES & Sửa lỗi` (`mo-supermario-v0`, `DeathPenaltyFix`, `XPosWrapFix`, `ButtonActions(7)`, `FrameSkip(4, max-2)`).
    2. Khối nhánh `Chỉ khi học (eval_mode=False)` trước vô hướng hóa (`NoProgressTruncation`, `MarioRewardShaping`, `RandomNoopStart(30)`).
    3. `2. Vô hướng hóa & Quan sát` (`ScalarizeReward(w)`, `GrayResize(84×84)`, `FrameStack(4)`, `RecordEpisodeStatistics`) + nhánh `NormalizeReward(γ)` chỉ bật khi học ở sau `RecordEpisodeStatistics`.
    4. `3. Thân Nature-CNN (1.684M)` nhận `s_t (B, 4, 84, 84)` → `h_t (B, 512)`.
    5. `4a. Đầu Actor (3,591)` và `4b. Đầu Critic (513)`.
- [ ] **Step 2: Cập nhật `make_fig7_failures()` tách bạch trực quan phân bố quá trình học / Pha 1 và kết quả chấm chuẩn của checkpoint nộp (`--seed 2026`)**
  - Panel `(a) Màn 1-1`: Tách màu trực quan giữa các mốc đánh giá định kỳ lúc đang học (`evals.csv`, `n=40`, màu cam nhạt — lộ rõ 3 cụm điểm chết `898`, `1790`, `2475`) và **Đánh giá chuẩn nộp (`--seed 2026`, `n=20`, màu xanh đậm — `Flag = 100%`, `20/20` tại `x = 3161`)**.
  - Panel `(b) Màn 7-1`: Đối chiếu trực tiếp trên cùng trục tọa độ `x_pos` giữa **Pha 1 (`8M`, `--seed 2026`, `Flag = 70%`, màu cam — thất bại tại `867×2`, `1388`, `2168–2201`)** và **Pha 2 Nộp (`9.51M`, `--seed 2026`, `Flag = 80%`, màu xanh đậm — `0/20` chết ở `1388` & `2180`, chỉ còn `366`, `867×2`, `1925`)**, kèm dải nền mờ của `evals.csv` để thấy rõ mật độ điểm nghẽn lịch sử mà không còn con số gộp `73.3%` gây hiểu nhầm.
- [ ] **Step 3: Chạy `python reports/figures/scripts/plot_paper_figures.py` và đọc trực tiếp các file `.pdf` bằng `read_file` để kiểm tra thị giác**
  - Expected: Cả 7 file PDF xuất thành công, không chồng chữ, không tràn khung, ký hiệu khớp văn bản.

---

### Task 2: Tái cấu trúc `reports/bao-cao-nhom-1.tex` theo quy chuẩn UET + `research-paper-writer`

**Files:**
- Modify: `reports/bao-cao-nhom-1.tex`

**Interfaces:**
- Consumes: `reports/figures/fig1_teaser.pdf` .. `fig7_failures.pdf`
- Produces: `reports/bao-cao-nhom-1.tex`

- [ ] **Step 1: Viết lại Trang 1 (Tiêu đầu UET + Tóm tắt 5 câu + Từ khóa + Mục Mở đầu hình phễu ngược)**
  - Tiêu đầu chuẩn `ĐẠI HỌC QUỐC GIA HÀ NỘI` / `TRƯỜNG ĐẠI HỌC CÔNG NGHỆ`, `Ngành: Trí tuệ nhân tạo` (không ghi GVHD), tên đề tài nhân quả, 4 thành viên kèm MSSV (`Trần Trung Tín – 24022465`, `Đào Văn Việt – 24022489`, `Lưu Uyên Sơn – 24022441`, `Trần Đức Quang – 24022435`).
  - Khối **TÓM TẮT** 5 câu chuẩn kèm dòng ***Từ khóa:*** (4 cụm từ khóa theo Phụ lục 03 UET).
  - Mục không đánh số hoặc đánh số chuẩn **Mở đầu** theo phễu ngược (`Bối cảnh & Công trình liên quan [1–5] -> Nút thắt phình ngược entropy -> Ý tưởng cốt lõi -> 3 Đóng góp chính theo khuôn Chẩn đoán -> Cơ chế -> Tác động định lượng`), không đặt bảng hay biểu đồ kết quả trên Trang 1.
- [ ] **Step 2: Bố trí Hình 1 Teaser ở đầu Trang 2 và chuẩn hóa Mục 1 (`1.1–1.4`) + Mục 2 (`RQ1`, tách `2.1` và `2.2`)**
  - Đặt `fig1_teaser.pdf` ở đầu Trang 2 ngay sau phần Mở đầu; đặt `fig2_architecture.pdf` trong Mục `1.1`.
  - Chuẩn hóa toàn bộ toán tử chữ đứng Roman (`\mathrm{log}`, `\mathrm{exp}`, `\mathrm{mean}`, `\operatorname{clip}`) trong Mục `1.2–1.3`; đặt Bảng 1 (`pytest`) ở cuối Mục `1.4` sau phần giải thích 4 lỗi kỹ thuật.
  - Đầu Mục 2 khai báo rõ 4 câu hỏi nghiên cứu `RQ1 -> RQ2 -> RQ3 -> RQ4` đúng thứ tự tăng dần; chia `2.1` (dẫn dắt cấu hình → Bảng 2) và `2.2` (phân tích tốc độ & hiệu ứng cộng hưởng → Bảng 3) để xóa tình trạng dồn 3 bảng không lời dẫn.
- [ ] **Step 3: Chuẩn hóa Mục 3 (`RQ2`), Mục 4 (`RQ3`), Mục 5 (`RQ4`) và Mục 6 + Tài liệu tham khảo chuẩn Phụ lục 04 UET**
  - Gắn liền từng hình đường cong học (`Hình 3, 4, 5`) với đoạn phân tích tương ứng (không lệch trang chữ–hình).
  - Mục 4 gắn nhãn `RQ3` (Ablation `γ = 0.90` vs `0.99` trên 2 seed).
  - Mục 5 gắn nhãn `RQ4`, khớp với Hình 7 mới, giải thích đủ cả 4 lượt chết của checkpoint nộp `7-1` (`x = 867` ở lượt 4 & 9 do đồng pha `noop_steps = 19`; `x = 366` ở lượt 10 và `x = 1925` ở lượt 5 do phương sai lấy mẫu ngẫu nhiên với `H = 0.517` dù cùng `noop_steps = 11` với lượt 8 chạm cờ `2857`), kèm tiểu mục `5.1 Giới hạn của phương pháp` và ngôn ngữ khách quan (không phóng đại tuyệt đối).
  - Mục 6 cập nhật Bảng 6 đủ Họ tên + MSSV + nhánh Git của 4 thành viên (bảo toàn 100% nội dung phân công), bỏ `\clearpage` cứng thừa, kết thúc bằng **Kết luận** và mục **Tài liệu tham khảo** `[1]..[6]` đúng quy cách Phụ lục 04 UET.

---

### Task 3: Biên dịch PDF bằng `tectonic`, kiểm tra trực quan từng trang và chạy `pytest`

**Files:**
- Output: `reports/bao-cao-nhom-1.pdf`

- [ ] **Step 1: Biên dịch `reports/bao-cao-nhom-1.tex` bằng `tectonic` và kiểm tra log không có lỗi / tham chiếu `??`**
- [ ] **Step 2: Đọc toàn bộ các trang của `reports/bao-cao-nhom-1.pdf` bằng `read_file` để kiểm tra thị giác từng trang**
  - Xác nhận: Trang 1 sạch bảng/biểu đồ kết quả; Hình 1 ở đầu Trang 2; không trang nào dồn 3 bảng không lời dẫn; chữ–hình khớp trang; tổng số trang `≤ 8 trang` cân đối (không dùng `\vspace` âm).
- [ ] **Step 3: Chạy `pytest -q` xác nhận toàn bộ 89/89 bài kiểm thử của dự án vẫn xanh 100%**
