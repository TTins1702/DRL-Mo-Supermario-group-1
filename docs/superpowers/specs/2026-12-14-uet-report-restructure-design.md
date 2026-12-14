# Thiết kế Tái cấu trúc Báo cáo Đồ án theo Quy chuẩn Học thuật UET (`≤ 8 trang`)

- **Ngày tạo:** 2026-12-14
- **Phạm vi công việc:** Thay đổi nhỏ–vừa trên 2 tệp trong `reports/` (`reports/bao-cao-nhom-1.tex` và `reports/figures/scripts/plot_paper_figures.py`), sau đó biên dịch lại `reports/bao-cao-nhom-1.pdf`.

---

## 1. Mục đích & Lý do (Intent and the Why)

Bản báo cáo hiện tại viết theo lối *paper hội nghị có Teaser ở Trang 1* nên đẩy khối *Đóng góp chính* và biểu đồ kết quả màn phụ `7-1` lên ngay đầu Trang 1 trước khi giới thiệu bài toán/phương pháp, đồng thời dồn 3 bảng liên tiếp trên Trang 3, đảo thứ tự nhãn `RQ1 → RQ3 → RQ2 → RQ4`, thiếu danh mục *Tài liệu tham khảo* và còn vài chi tiết trên Hình 2, Hình 7 dễ gây hiểu lầm khi vấn đáp.

Đợt chỉnh sửa này chuyển báo cáo sang **quy chuẩn trình bày học thuật của Trường ĐH Công nghệ – ĐHQGHN (UET) phiên bản thu gọn vừa khít `≤ 8 trang`**, đảm bảo mạch đọc tuyến tính tự nhiên, khoa học và chuẩn mực.

---

## 2. Mục tiêu, Phi mục tiêu & Điều cần tránh (Goals, Non-Goals, Anti-Goals)

- **Mục tiêu:**
  1. Áp dụng tiêu đầu UET (ngành **Trí tuệ nhân tạo**, không ghi GVHD, đầy đủ Họ tên + MSSV 4 thành viên), chuẩn **TÓM TẮT + Từ khóa** (Phụ lục 03 UET) và **TÀI LIỆU THAM KHẢO** (Phụ lục 04 UET).
  2. Tổ chức lại mạch nội dung tuần tự: *Mở đầu → 1. Cài đặt → 2. Thiết lập & Hiệu năng → 3. Đường cong học → 4. Thí nghiệm so sánh → 5. Phân tích thất bại & Giới hạn → 6. Phân công & Kết luận → Tài liệu tham khảo*; mọi bảng và hình chỉ xuất hiện **sau** đoạn văn dẫn chiếu.
  3. Chuẩn hóa lại các hình dễ gây hiểu nhầm trong `plot_paper_figures.py` (sơ đồ chuỗi wrapper đúng thứ tự `mario_ppo/env.py`; biểu đồ thất bại tách bạch quá trình học/Pha 1 với kết quả chấm chuẩn của checkpoint nộp) và giải thích đủ cả 4 lượt thất bại (`x = 366, 867×2, 1925`) của màn `7-1`.
- **Phi mục tiêu:** Không thay đổi bất kỳ mã nguồn thuật toán `mario_ppo/`, bài kiểm thử `tests/` hay dữ liệu thực nghiệm `runs/`.
- **Điều cần tránh:**
  - Không thêm các trang thủ tục rời của khóa luận 50–75 trang (trang bìa rời, phụ bìa, lời cam đoan, mục lục rời) làm vượt trần cứng **`tối đa 8 trang, PDF`** của `de-bai.md`.
  - Không làm mất các phân tích đáp ứng thang chấm CLO1–CLO4 UET (phân tích độ phức tạp giải pháp, tách bạch `terminated`/`truncated`, đánh đổi mạnh/yếu, giới hạn phương pháp).

---

## 3. Ràng buộc (Constraints)

- Tổng số trang file `reports/bao-cao-nhom-1.pdf` sau khi biên dịch bằng XeLaTeX **bắt buộc `≤ 8 trang`** (mục tiêu 7,5–8 trang cân đối, không có trang trắng dở dang).
- Font chữ chính `Times New Roman`, đánh số trang căn giữa dưới chân trang, các mục đánh số Ả-rập (`1.`, `1.1.`, ...), tiêu đề **Bảng** đặt ở trên bảng, tiêu đề **Hình** đặt ở dưới hình.
- Giữ nguyên 100% số liệu thực nghiệm thật từ `runs/` và nội dung phân công công việc mới nhất của 4 thành viên trong `bao-cao-nhom-1.tex`.

---

## 4. Các Phương án Đã Cân nhắc (Approaches)

| Phương án | Mô tả | Đánh đổi | Quyết định |
|---|---|---|---|
| **Cách A (Đã chọn)** | **Form UET thu gọn `≤ 8 trang` + Mạch tuyến tính + Cập nhật lại hình trong `plot_paper_figures.py`** | **Ưu:** Vừa chuẩn chất học thuật UET, vừa an toàn tuyệt đối với trần 8 trang, vừa sửa triệt để cả mạch bảng/hình lẫn các chi tiết dễ bị hỏi xoáy trên Hình 2 & Hình 7.<br>**Nhược:** Chỉnh cả `.tex` và script vẽ hình. | **CHỌN** |
| **Phương án 2** | Chỉ đổi vị trí văn bản/hình trong `.tex`, giữ nguyên toàn bộ file hình PDF cũ | **Ưu:** Nhanh.<br>**Nhược:** Hình 7 vẫn hiện `flag=88.3%` và `73.3%` gây nhầm lẫn với kết quả nộp; Hình kiến trúc vẫn gộp chung thứ tự wrapper lúc học. | Loại |
| **Cách B** | Thêm 1 trang bìa khung viền UET rời + 8 trang nội dung (tổng 9 trang PDF) | **Ưu:** Có bìa giống ĐATN.<br>**Nhược:** Rủi ro vi phạm quy định cứng `tối đa 8 trang, PDF` khi chấm. | Loại |

---

## 5. Các Quyết định Thiết kế Cụ thể (How It Gets Built)

### 5.1. Phần do người dùng chốt
1. Chọn **Cách A** (tích hợp tiêu đầu UET trên Trang 1, không làm trang bìa rời, tổng `≤ 8 trang`).
2. **Không ghi giảng viên hướng dẫn**; ghi rõ **`Ngành: Trí tuệ nhân tạo`**.
3. Danh sách chính thức 4 thành viên Nhóm 1 (dùng thống nhất ở đầu Trang 1 và Bảng 6):
   - `Trần Trung Tín — 24022465`
   - `Đào Văn Việt — 24022489`
   - `Lưu Uyên Sơn — 24022441`
   - `Trần Đức Quang — 24022435`

### 5.2. Đề xuất chi tiết về cấu trúc & hình vẽ (Our Calls)
1. **Trang 1 (Tiêu đầu UET + Tóm tắt + Mở đầu + Mục 1.1):**
   - Tiêu đầu: `ĐẠI HỌC QUỐC GIA HÀ NỘI — TRƯỜNG ĐẠI HỌC CÔNG NGHỆ`, `Ngành: Trí tuệ nhân tạo`, học phần `Học tăng cường (HK1, 2026–2027)`, tên đề tài in hoa đậm, danh sách 4 sinh viên kèm MSSV.
   - **TÓM TẮT** văn xuôi gọn (~180–220 từ, không nhồi lặp) kèm dòng ***Từ khóa:*** *Học tăng cường sâu, Tối ưu hóa chính sách cắt ngưỡng (PPO), Học chuyển giao, Điều tiết entropy* (đúng chuẩn tối đa 4 cụm từ khóa của Phụ lục 03 UET). Xóa bỏ khối *Đóng góp chính* và Hình Teaser khỏi Trang 1.
   - Thêm tiểu mục mở đầu ngắn (**Đặt vấn đề & Mục tiêu**) dẫn dắt bài toán `mo-supermario-v0`, phương pháp tiếp cận và phạm vi 6 phần của báo cáo; bỏ các nhãn viết tắt `RQ1..RQ4` bị đảo thứ tự trên tiêu đề mục để tiêu đề chuẩn quy cách báo cáo UET.
2. **Mục 1 (`1.1` → `1.4`):**
   - **Hình 1 (Kiến trúc & Luồng dữ liệu — sửa trong `plot_paper_figures.py`):** Vẽ đúng thứ tự chuỗi wrapper thật trong `mario_ppo/env.py`: `FrameSkip(4)` → `[Chỉ lúc học: NoProgressTruncation → MarioRewardShaping → RandomNoopStart(30)]` → `ScalarizeReward(w)` → `GrayResize(84×84)` → `FrameStack(4)` → `RecordEpisodeStatistics` → `[Chỉ lúc học: NormalizeReward(γ)]` → Thân `Nature-CNN` → Đầu `Actor` & `Critic`.
   - **Bảng 1 (`pytest`)** đặt ở cuối Mục `1.4` sau khi đã trình bày xong 4 lỗi kỹ thuật liên nền tảng.
3. **Mục 2 (`2.1` Thiết lập cấu hình & Chiến lược theo màn, `2.2` Hiệu năng tính toán & Kết quả đánh giá chuẩn):**
   - Tách 2 tiểu mục có lời dẫn trước mỗi bảng để không xếp 3 bảng sát nhau: `2.1` dẫn dắt thiết kế siêu tham số rồi mới đặt **Bảng 2**; `2.2` phân tích tốc độ CPU/GPU/Colab và giao thức `--episodes 20 --seed 2026` rồi đặt **Bảng 3** kèm **Hình 2** (đồ thị tổng hợp *Tỉ lệ chạm cờ chuẩn theo Ngân sách bước* cho `1-1`, `4-1`, `7-1 Pha 1 → Pha 2`).
4. **Mục 3 (`3.1` Màn `1-1` & `4-1`, `3.2` Chẩn đoán phình ngược entropy hai pha trên `7-1`):**
   - Sắp xếp mỗi hình (**Hình 3**: `1-1`, **Hình 4**: `4-1`, **Hình 5**: `7-1`) đi liền với đoạn phân tích của chính hình đó, xử lý dứt điểm lỗi lời bình Hình 5 nhảy lên trước hình.
5. **Mục 4 (Thí nghiệm so sánh Ablation `γ = 0.90` vs. `γ = 0.99` trên 2 seed):**
   - Giả thuyết & kiểm soát biến → **Hình 6** + **Bảng 4** → Kết luận đánh đổi tốc độ đầu kỳ vs. độ ổn định cuối kỳ.
6. **Mục 5 (`5.1` Phân tích vị trí thất bại & Hiệu quả tinh chỉnh Pha 2, `5.2` Giới hạn của phương pháp):**
   - **Hình 7 (sửa trong `plot_paper_figures.py`):** Panel (a) và (b) tách biệt rõ phân bố tọa độ cuối lượt của **checkpoint nộp chính thức (`--seed 2026`, `n=20`: `1-1` đạt `100%`, `7-1 Pha 2` đạt `80%`)** với các lượt thất bại trong quá trình học / `7-1 Pha 1` (`70%`), kèm panel/biểu đồ đối chiếu trực quan hiệu quả Pha 1 vs. Pha 2 trên `7-1` — loại bỏ hoàn toàn tiêu đề gộp `flag=88.3%` và `flag=73.3%` dễ gây hiểu lầm.
   - Văn bản và **Bảng 5** giải thích trọn vẹn cả **4 lượt thất bại** của checkpoint nộp `7-1` (`ket-qua-7-1.json`): 2 lượt va chạm đồng pha cố định tại `x = 867` (lượt thứ 4 và 9, cùng `noop_steps = 19`) và 2 lượt nhiễu lấy mẫu ngẫu nhiên (`Categorical.sample`, `H = 0.517`) tại `x = 366` (lượt 10) và `x = 1925` (lượt 5, dù cùng `noop_steps = 11` với lượt 8 đã chạm cờ `x = 2857`), trong khi xóa sạch `0/20` thất bại ở bệ pháo `1388` và Hammer Bros `2180`.
7. **Mục 6 & Tài liệu tham khảo:**
   - Bỏ `\clearpage` cứng gây trống nửa trang; trình bày **Bảng 6** với đầy đủ Họ tên + MSSV + nhánh Git của 4 thành viên, đoạn **Kết luận** tổng kết kết quả đạt được, và mục **Tài liệu tham khảo** đánh số `[1]..[5]` đúng quy cách Phụ lục 04 UET (Schulman et al. 2016 GAE, Schulman et al. 2017 PPO, Mnih et al. 2015 Nature-CNN, Alegre et al. 2023 MO-Gymnasium, Tài liệu đề bài học phần).

---

## 6. Phần để Người thực thi Tự cân chỉnh (What's Left to the Builder)

- Tinh chỉnh vi mô khoảng cách dọc (`vspace`, kích thước `figsize` các hình trong khoảng `2.1–2.7 in`) sau khi chạy `xelatex` để các bảng/hình neo đúng trang và tổng báo cáo kết thúc gọn đẹp ở cuối trang 8 (tuyệt đối không lố sang trang 9).
