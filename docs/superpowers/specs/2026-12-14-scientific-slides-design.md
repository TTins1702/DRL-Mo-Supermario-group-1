# Thiết kế Bộ Slide Thuyết trình 10 phút: PPO Chinh phục Super Mario Bros (`PDF` & `PPTX`)

- **Ngày tạo:** 2026-12-14
- **Tham chiếu mẫu:** `D:\CN12_2024_2028\Nam_3\DL\Assignments\NER-UET\slides` (`slides.tex`, `build_pptx.py`, `build_slide_figures.py`, `build_slides.py`)
- **Hướng dẫn khoa học:** `scientific-slide-creator` (`<= 3-4` điểm ngắn mỗi slide, không văn xuôi dài, 1 trọng tâm hình/bảng mỗi slide)

---

## 1. Mục đích & Yêu cầu
Xây dựng bộ slide trình chiếu 10 phút (+5 phút hỏi đáp) phục vụ chấm điểm Hạng mục E (5đ) và chuẩn đầu ra CLO1–CLO4, xuất đồng bộ hai định dạng:
1. `slides/Nhom1_MarioPPO_Slides.pdf` (biên dịch từ `slides/slides.tex` qua `tectonic` — vector sắc nét).
2. `slides/Nhom1_MarioPPO_Slides.pptx` (sinh bằng `slides/build_pptx.py` — đồng bộ 1–1 về nội dung, màu sắc và bảng biểu để chỉnh sửa linh hoạt).

## 2. Quy chuẩn Thẩm mỹ & Bố cục (Phong cách ACL/NeurIPS tối giản từ `NER-UET`)
- **Canvas & Typography:** Khung hình `16:9` nền trắng tinh (`#FFFFFF`), chữ Charcoal (`#111827`), tiêu đề & nội dung `Arial`, mã nguồn `Consolas`.
- **Bảng màu ngữ nghĩa nhất quán toàn bài:**
  - Deep Navy (`#0B5394`): Phương pháp nhóm / Pha 2 / `1-1` / `γ = 0.90` / Điểm nhấn chính.
  - Burnt Vermilion (`#C84B00`): Đối chứng / Pha 1 / `γ = 0.99` / Rủi ro entropy.
  - Teal (`#0F766E`): Đạt chuẩn / Mốc `0.80` / Cải thiện tích cực / `4-1` Transfer.
  - Plum (`#8B3A75`): Entropy `H(π)` / Đầu Critic.
  - Crimson (`#B91C1C`): Điểm chết / Lỗi kỹ thuật đã khắc phục.
- **Điều hướng:** Thanh Breadcrumb 5 phần trên đầu các slide nội dung (`1. Bài toán · 2. Phương pháp · 3. Thực nghiệm · 4. Phân tích · 5. Kết luận`) tô đậm phần hiện tại; chân trang ghi `Nhóm 1 · Đồ án Học tăng cường (UET-VNU) | <k> / 14`.
- **Bảng & Khối nhấn:** Bảng kiểu `booktabs` chỉ kẻ 3 đường ngang, không kẻ dọc, không tô nền tiêu đề; dùng thanh viền trái mảnh (`accentblock` / `_add_accent_block`) thay vì hộp bo tròn nặng nề, tắt toàn bộ `drop shadow` trong PPTX.

## 3. Cấu trúc 14 Slide (~40–45 giây/slide = 10 phút)
1. **Slide 01:** Trang bìa — `ĐẠI HỌC QUỐC GIA HÀ NỘI · TRƯỜNG ĐẠI HỌC CÔNG NGHỆ`, Ngành `Trí tuệ nhân tạo`, tiêu đề nhân quả, danh sách 4 thành viên + MSSV (`Trần Trung Tín — 24022465`, `Đào Văn Việt — 24022489`, `Lưu Uyên Sơn — 24022441`, `Trần Đức Quang — 24022435`).
2. **Slide 02:** Mục lục Tổng quan — Bảng 5 bước lập luận khoa học (`01` → `05`).
3. **Slide 03 (1. Bài toán):** Mô hình hóa MDP `mo-supermario-v0` & Giao thức Đánh giá Lấy mẫu Ngẫu nhiên (`--episodes 20 --seed 2026`).
4. **Slide 04 (1. Bài toán):** 3 Thách thức Tự thân & Chuỗi Wrapper (`eval_mode=False` cô lập `NoProgressTruncation`, `MarioRewardShaping`, `RandomNoopStart`, `NormalizeReward`).
5. **Slide 05 (2. Phương pháp):** Kiến trúc `ActorCritic` Nature-CNN (`1.688M` tham số), Khởi tạo Trực giao (`gain=0.01`) & Tỷ trọng Bộ kiểm thử `89/89 pytest`.
6. **Slide 06 (2. Phương pháp):** Toán học GAE (tách `terminated` $d_t$ vs. `truncated` $c_t$) & Hàm mất mát PPO-Clip (kèm công thức sắc nét render từ matplotlib cho PPTX).
7. **Slide 07 (2. Phương pháp):** Chẩn đoán Phình ngược Entropy Cuối kỳ (`H: 0.570 → 0.753`) & Chiến lược 2 Pha + Học chuyển giao (`init_ckpt`).
8. **Slide 08 (3. Thực nghiệm):** Kiểm chứng `RQ1` — Thiết lập, Tốc độ CPU/GPU (`SPS`) & Bảng kết quả Chuẩn `--seed 2026`.
9. **Slide 09 (3. Thực nghiệm):** Kiểm chứng `RQ2` — Động học Hội tụ `1-1` (`4M`) vs. Hiệu ứng Chuyển giao `4-1` (`6M`).
10. **Slide 10 (3. Thực nghiệm):** Kiểm chứng `RQ2` — Bước chuyển pha Nén Entropy trên `7-1` (`8M` Pha 1 → `9.51M` Pha 2).
11. **Slide 11 (3. Thực nghiệm):** Kiểm chứng `RQ3` — Ablation 2 seed `γ = 0.90` vs. `γ = 0.99` & Chọn điểm cân bằng `γ = 0.95`.
12. **Slide 12 (4. Phân tích):** Kiểm chứng `RQ4` — Giải phẫu Điểm chết theo tọa độ `x_pos` (`1-1` & `7-1`), 4 lượt rớt còn lại & Kiểm chứng 5 seed (`0.860 ± 0.058`).
13. **Slide 13 (5. Kết luận):** Giới hạn Phương pháp, Hướng Phát triển & Chuyển sang Demo Video Chuẩn (`1-1.mp4`, `4-1.mp4`, `7-1.mp4`) + Phân công Nhóm.
14. **Slide 14:** Cảm ơn Thầy/Cô & Hỏi đáp (`Q&A`).
