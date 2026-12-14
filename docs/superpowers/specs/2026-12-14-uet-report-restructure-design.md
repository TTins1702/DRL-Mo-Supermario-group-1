# Thiết kế Tái cấu trúc Báo cáo Đồ án: Kết hợp Quy chuẩn Học thuật UET & `research-paper-writer` (`≤ 8 trang`)

- **Ngày tạo:** 2026-12-14
- **Phạm vi công việc:** Tái cấu trúc `reports/bao-cao-nhom-1.tex` và nâng cấp `reports/figures/scripts/plot_paper_figures.py`, biên dịch kiểm chứng `reports/bao-cao-nhom-1.pdf` (`≤ 8 trang`).

---

## 1. Mục đích & Lý do (Intent and the Why)

Bản báo cáo trước đây đã áp dụng một số kỹ thuật của `research-paper-writer` (Tóm tắt 5 câu, Hình 1 Teaser, 3 đóng góp chính, bảng `booktabs` và hình vector Okabe-Ito), nhưng lại **bỏ khuyết phần Mở đầu hình phễu ngược (Introduction Inverted Funnel)** nên *Tóm tắt*, *Đóng góp chính* và *Hình 1 Teaser* va thẳng vào nhau ngay giữa Trang 1 trước khi bài toán được giới thiệu. Đồng thời, bản cũ dồn 3 bảng liên tiếp trên Trang 3, đánh số ngược `RQ1 → RQ3 → RQ2 → RQ4`, thiếu thông tin định danh chuẩn UET, thiếu mục *Tài liệu tham khảo*, và còn 2 chi tiết trên Hình 2 & Hình 7 dễ gây hiểu nhầm khi vấn đáp.

Bản thiết kế cập nhật này **hợp nhất hài hòa Quy chuẩn học thuật UET (thu gọn trong `≤ 8 trang`) với các nguyên tắc cốt lõi của `research-paper-writer`**: giữ nguyên sức nặng thuyết phục của một bài báo khoa học hạng A nhưng có phần Mở đầu dẫn dắt mượt mà, không nhảy cóc bảng/biểu đồ ở Trang 1 và khép kín mọi kẽ hở kỹ thuật.

---

## 2. Mục tiêu, Phi mục tiêu & Điều cần tránh (Goals, Non-Goals, Anti-Goals)

- **Mục tiêu:**
  1. **Chuẩn hóa phần đầu Trang 1 theo UET + `research-paper-writer`:** Tiêu đầu ĐHQGHN – Trường ĐH Công nghệ (`Ngành: Trí tuệ nhân tạo`, không ghi GVHD, đủ Họ tên + MSSV 4 thành viên), tiêu đề nhân quả `[Cơ chế cốt lõi] + [Hiệu quả bản chất] + [Bài toán]`, **TÓM TẮT 5 câu chuẩn** kèm ***Từ khóa*** (≤ 4 cụm theo Phụ lục 03 UET), tiếp nối ngay bằng mục **Mở đầu (Inverted Funnel: Bối cảnh → Công trình nền tảng `[1–4]` → Nút thắt phình ngược entropy → Ý tưởng cốt lõi → 3 Đóng góp chính theo khuôn `Chẩn đoán → Cơ chế → Tác động định lượng`, không viết đoạn roadmap thừa)**.
  2. **Đặt Hình 1 (Teaser) ở đầu Trang 2 (`Top of Page 2` theo đúng `research-paper-writer`):** Xuất hiện *sau* khi mục Mở đầu ở Trang 1 đã giới thiệu xong bài toán và nút thắt (nên Trang 1 hoàn toàn sạch bảng/biểu đồ kết quả, đồng thời vẫn giữ đúng quy tắc `Never use a neural architecture block diagram as Figure 1`).
  3. **Chuẩn hóa 4 Câu hỏi nghiên cứu (`RQ1 → RQ2 → RQ3 → RQ4`) đúng thứ tự tăng dần** khớp với khung 6 mục của `de-bai.md`, giãn đều các bảng có lời dẫn trước–sau và phân tích theo **xu hướng cấu trúc & hiệu ứng cộng hưởng (synergy)** thay vì đọc lại từng dòng bảng.
  4. **Nâng cấp Hình 2 & Hình 7 trong `plot_paper_figures.py`**, giải thích trọn vẹn cả 4 lượt thất bại (`366, 867×2, 1925`) của màn `7-1`, và bổ sung **Tài liệu tham khảo** chuẩn Phụ lục 04 UET.
- **Phi mục tiêu:** Không thay đổi mã nguồn `mario_ppo/`, bộ kiểm thử `tests/` hay dữ liệu thực nghiệm `runs/`. (Phần slide thuyết trình theo `scientific-slide-creator` sẽ thực hiện riêng nếu nhóm yêu cầu sau khi chốt PDF báo cáo).
- **Điều cần tránh (`Gotchas` từ `research-paper-writer` & `de-bai.md`):**
  - **Không dùng `\vspace` âm (Layout Hacking)** hoặc bóp méo font/lề để ép trang; kiểm soát dung lượng bằng văn phong học thuật cô đọng để tự nhiên nằm gọn trong `≤ 8 trang`.
  - **Không phóng đại tuyệt đối (No Overclaiming):** Thay các cụm tuyệt đối bằng khẳng định chính xác theo miền thực nghiệm (ví dụ: *"xóa bỏ thất bại tại cụm Hammer Bros trên 20 lượt chấm chuẩn"*, *"giảm gần một nửa độ lệch chuẩn qua 5 seed"*).
  - Không làm trang bìa/mục lục rời kiểu ĐATN 50–75 trang gây lố trần 8 trang PDF.

---

## 3. Ràng buộc Kỹ thuật & Ký hiệu Khoa học (Constraints)

1. **Quy cách văn bản UET & Giới hạn trang:** Khổ A4, font chính `Times New Roman`, đánh số trang căn giữa dưới chân trang, đánh số mục Ả-rập, tiêu đề **Bảng** ở trên bảng (chuẩn `booktabs` 3 đường ngang, không kẻ dọc, có `\uparrow`/`\downarrow`, **đậm** tốt nhất, \underline{gạch chân} tốt thứ hai), tiêu đề **Hình** ở dưới hình (cấu trúc tự thân 3 phần: **Câu tóm tắt đậm.** Hướng dẫn panel `(a), (b)`. Điểm nhấn định lượng). Tổng số trang PDF **`≤ 8 trang`**.
2. **Quy chuẩn ký hiệu toán học (`research-paper-writer` Step 4):**
   - *Intuition First, Math Second:* Nêu câu trực giác thuật toán và khai báo không gian/chiều biến trước mỗi phương trình, gắn `\underbrace{...}_{\text{Vai trò ngữ nghĩa}}`, giải thích hệ quả vận hành ngay sau phương trình.
   - Nhất quán kiểu chữ: vô hướng/chỉ số viết nghiêng thường (`t, \gamma, \lambda, \epsilon, c_1, c_2`); véc-tơ viết đậm thường (`\mathbf{r}_t, \mathbf{w}, \mathbf{h}_t, \mathbf{z}_t, \boldsymbol{\theta}`); ma trận viết đậm hoa (`\mathbf{W}_\pi`); tập hợp/không gian/hàm mất mát dùng `\mathcal` hoặc `\mathbb` (`\mathcal{A}, \mathcal{L}, \mathbb{R}`); hàm và toán tử dùng chữ đứng Roman (`\mathrm{log}, \mathrm{exp}, \mathrm{mean}, \operatorname{clip}`), không để trùng lặp ký hiệu.

---

## 4. Các Phương án Đã Cân nhắc (Approaches)

| Phương án | Mô tả | Đánh đổi | Quyết định |
|---|---|---|---|
| **Cách A + `research-paper-writer` (Đã chọn)** | **Tiêu đầu & Mở đầu chuẩn UET ở Trang 1 + Hình 1 Teaser ở đầu Trang 2 + `RQ1..RQ4` đúng thứ tự + Sửa Hình 2 & Hình 7 + Tài liệu tham khảo UET (`≤ 8 trang`)** | **Ưu:** Kết hợp trọn vẹn tính chuẩn mực của báo cáo UET với sức thuyết phục thị giác & toán học của bài báo hạng A; Trang 1 không còn bị nhồi bảng/biểu đồ sớm; giữ đúng quy tắc Figure 1 Teaser & Figure 2 Architecture.<br>**Nhược:** Cần tinh chỉnh đồng bộ cả `.tex` và `plot_paper_figures.py`. | **CHỌN** |
| **Phương án chỉ sửa `.tex`** | Giữ nguyên toàn bộ file hình PDF hiện tại, chỉ dời vị trí trong `.tex` | **Ưu:** Nhanh.<br>**Nhược:** Còn tồn tại con số gộp `flag=88.3%` và `73.3%` trên Hình 7 và gộp chung thứ tự wrapper trên Hình 2. | Loại |
| **Cách B (Bìa rời ĐATN)** | Thêm trang bìa khung viền rời + 8 trang nội dung (9 trang PDF) | **Ưu:** Giống khóa luận.<br>**Nhược:** Vượt trần `tối đa 8 trang, PDF` của đề bài. | Loại |

---

## 5. Cấu trúc Chi tiết Từng Phần (Section & Figure Blueprint)

### 5.1. Thông tin cố định do người dùng chốt
- **Cơ quan / Ngành:** `ĐẠI HỌC QUỐC GIA HÀ NỘI — TRƯỜNG ĐẠI HỌC CÔNG NGHỆ` | `Ngành: Trí tuệ nhân tạo` (không ghi GVHD).
- **Thành viên Nhóm 1:** `Trần Trung Tín (24022465)`, `Đào Văn Việt (24022489)`, `Lưu Uyên Sơn (24022441)`, `Trần Đức Quang (24022435)`.

### 5.2. Bố cục chi tiết 8 trang (Our Calls)
- **Trang 1 — Tiêu đầu UET, Tóm tắt (5 câu + 4 Từ khóa) & Mở đầu (Inverted Funnel):**
  - Không đặt bất kỳ bảng hay biểu đồ kết quả nào trên Trang 1.
  - Mục **Mở đầu** đi từ thách thức điều khiển từ điểm ảnh trên `mo-supermario-v0` `[1–4]` → chẩn đoán nút thắt *phình ngược entropy cuối kỳ* trên màn khó → cơ chế kết hợp wrapper huấn luyện, học chuyển giao và điều tiết entropy hai pha → kết bằng **3 gạch đầu dòng Đóng góp chính** (`Chẩn đoán → Cơ chế → Tác động định lượng`, viết sắc gọn không lặp nguyên văn câu chữ của Tóm tắt) và dẫn sang Hình 1.
- **Đầu Trang 2 & Mục 1 — Phương pháp Cài đặt, Kiến trúc, Độ phức tạp và Kiểm thử (`1.1` → `1.4`):**
  - **Hình 1 (Teaser — đầu Trang 2):** `(a)` Đối chiếu thất bại Pha 1 (`H=0.753`) và khắc phục Pha 2 (`H=0.517`) trên màn `7-1`; `(b)` Đồ thị đánh đổi Pareto `Tỉ lệ chạm cờ chuẩn (--seed 2026)` theo `Ngân sách bước` đặt cả 3 màn nộp trong vùng tối ưu (`≥ 0.80`, `≤ 10M`).
  - **Hình 2 (Sơ đồ Kiến trúc & Luồng dữ liệu — trong Mục 1.1, cập nhật `plot_paper_figures.py`):** Vẽ chính xác chuỗi wrapper theo `mario_ppo/env.py` (`FrameSkip(4)` → nhánh `[train: NoProgressTruncation → MarioRewardShaping → RandomNoopStart(30)]` → `ScalarizeReward(w)` → `GrayResize(84×84)` → `FrameStack(4)` → `RecordEpisodeStatistics` → nhánh `[train: NormalizeReward(γ)]` → `Nature-CNN` → `Actor` / `Critic`), khớp 1–1 ký hiệu tensor với Mục `1.2–1.3`.
  - Mục `1.2` (Kiến trúc & Độ phức tạp không gian/thời gian), `1.3` (Phương trình GAE & PPO theo chuẩn *Intuition First, Math Second* và toán tử Roman đứng), `1.4` (4 lỗi kỹ thuật liên nền tảng → dẫn tới **Bảng 1: `pytest` 89/89**).
- **Mục 2 — Thiết lập Thực nghiệm và Hiệu năng Tổng thể (`RQ1`):**
  - Mở đầu Mục 2 nêu ngắn gọn 4 câu hỏi thực nghiệm `RQ1 → RQ2 → RQ3 → RQ4` theo đúng thứ tự `1–2–3–4`.
  - Tách thành `2.1` (Chiến lược cấu hình & học chuyển giao → **Bảng 2**) và `2.2` (Hiệu năng phần cứng CPU/GPU/Colab & kết quả giao thức chuẩn `--seed 2026` → **Bảng 3** + phân tích hiệu ứng cộng hưởng giữa mở rộng môi trường song song `N=16` và học chuyển giao).
- **Mục 3 — Đường cong học và Kiểm chứng Giả thuyết Cơ chế (`RQ2`):**
  - `3.1` Động học hội tụ trên `1-1` (**Hình 3**) và hiệu ứng chuyển giao trên `4-1` (**Hình 4**).
  - `3.2` Kiểm chứng trực tiếp giả thuyết phình ngược entropy và hiệu quả nén hai pha trên `7-1` (**Hình 5** đặt liền khối với lời bình, không tách lệch trang).
- **Mục 4 — Thí nghiệm Đối chứng: Độ nhạy Hệ số Chiết khấu `γ` (`RQ3 — Ablation Study`):**
  - Giả thuyết tầm nhìn hiệu dụng & kiểm soát biến trên 2 seed → **Hình 6** (dải `mean ± std`) + **Bảng 4** → Kết luận đánh đổi tốc độ đầu kỳ (`γ = 0.90` nhanh hơn `~31%`) vs. độ ổn định hàm giá trị cuối kỳ (`γ = 0.99`), lý giải việc chọn `γ = 0.95` cho `4-1` và `7-1`.
- **Mục 5 — Phân tích Trường hợp Thất bại và Giới hạn (`RQ4`):**
  - **Hình 7 (cập nhật `plot_paper_figures.py`):** Tách bạch trực quan bằng bảng màu ngữ nghĩa Okabe-Ito giữa các lượt thất bại trong quá trình học / `7-1 Pha 1 (0.70)` (màu cam/xám mờ) và **20 lượt chấm chuẩn của checkpoint nộp (`1-1: 1.00`, `7-1 Pha 2: 0.80`, màu xanh đậm)** — xóa bỏ con số trung bình gộp `flag=88.3%` và `73.3%` gây hiểu nhầm.
  - **Bảng 5** & văn bản giải thích đầy đủ cả **4 lượt thất bại** của checkpoint nộp `7-1`: 2 lượt va chạm đồng pha cố định tại `x = 867` (lượt 4 và 9, `noop_steps = 19`) và 2 lượt biến thiên lấy mẫu ngẫu nhiên (`H = 0.517`) tại `x = 366` (lượt 10) và `x = 1925` (lượt 5, cùng `noop_steps = 11` với lượt 8 đã chạm cờ `2857`), bên cạnh việc giảm `4/6 → 0/20` thất bại tại bệ pháo `1388` và Hammer Bros `2180`.
  - Tiểu mục `5.1 Giới hạn của phương pháp (Limitations)` nêu rõ 3 điều kiện biên (thiếu bộ nhớ tuần tự RNN cho đồng pha `noop_steps = 19`, giới hạn phân giải `84×84`, chi phí giả lập CPU NES).
- **Mục 6 — Phân công Công việc, Kết luận và Tài liệu tham khảo:**
  - **Bảng 6:** Đầy đủ Họ tên + MSSV + nhánh Git của 4 thành viên theo đúng phân công mới nhất.
  - **Kết luận** & danh mục **Tài liệu tham khảo** `[1]..[5]` chuẩn Phụ lục 04 UET (xếp ABC, định dạng chuẩn ngoặc kép, in nghiêng, `pp.`).

---

## 6. Phần để Người thực thi Tự cân chỉnh (What's Left to the Builder)

- Cân chỉnh độ cô đọng câu chữ và chiều cao khung hình `figsize` trong `plot_paper_figures.py` (không dùng `\vspace` âm!) để bản in `bao-cao-nhom-1.pdf` dàn đều, không chồng chữ và kết thúc gọn trong đúng `≤ 8 trang`.
