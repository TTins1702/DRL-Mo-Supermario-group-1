# Đồ án cuối kỳ Học tăng cường — Nhóm 1 (Mario PPO)

**Thành viên Nhóm 1 (Ngành Trí tuệ nhân tạo, Trường ĐH Công nghệ — ĐHQGHN):**
Trần Trung Tín (`24022465`) · Đào Văn Việt (`24022489`) · Lưu Uyên Sơn (`24022441`) · Trần Đức Quang (`24022435`).

Đề bài đầy đủ: `de-bai.md`. Báo cáo 8 trang: `reports/bao-cao-nhom-1.pdf`. Slide trình chiếu: `slides/Nhom1_MarioPPO_Slides.{pdf,pptx}`.

## Danh sách 3 checkpoint nộp chính thức & Lệnh chấm nhanh

> **Lưu ý cho màn thưởng ngoài danh sách `7-1`:** Thư mục `runs/7-1_seed1/` là checkpoint trung gian **Pha 1** (`8.00M` bước, `flag_rate = 0.70`) dùng làm đầu vào `init_ckpt` cho **Pha 2**. Checkpoint nộp chính thức của `7-1` nằm tại **`runs/7-1_stage2_finetune/checkpoints/step_001503232.pt`** (tổng tích lũy hai pha `9,506,816 <= 10M` bước, `flag_rate = 0.80`).

| Hạng mục | Màn | Checkpoint nộp chính thức | Tổng bước | Kết quả chuẩn (`--episodes 20 --seed 2026`) | JSON & Video |
| :--- | :---: | :--- | :---: | :---: | :--- |
| Bắt buộc (Mục 3.2) | `1-1` | `runs/1-1_seed1/checkpoints/step_004001792.pt` | `4,001,792` | **`1.00` (20/20)**, `mean_x = 3161` | `runs/1-1_seed1/{ket-qua-1-1.json, 1-1.mp4}` |
| Màn thưởng DS (Mục 3.3) | `4-1` | `runs/4-1_seed1/checkpoints/step_006000640.pt` | `6,000,640` | **`1.00` (20/20)**, `mean_x = 3593` | `runs/4-1_seed1/{ket-qua-4-1.json, 4-1.mp4}` |
| Điểm thưởng ngoài DS | `7-1` | `runs/7-1_stage2_finetune/checkpoints/step_001503232.pt` | `9,506,816` *(8.00M + 1.50M)* | **`0.80` (16/20)**, `mean_x = 2487` | `runs/7-1_stage2_finetune/{ket-qua-7-1.json, 7-1.mp4}` |

Lệnh tái lập toàn bộ kiểm thử và kết quả đánh giá chuẩn (Mục 4):

```bash
pytest -q                                                                                                       # 89/89 passed
python -m mario_ppo.evaluate --ckpt runs/1-1_seed1/checkpoints/step_004001792.pt --level 1-1 --episodes 20 --seed 2026
python -m mario_ppo.evaluate --ckpt runs/4-1_seed1/checkpoints/step_006000640.pt --level 4-1 --episodes 20 --seed 2026
python -m mario_ppo.evaluate --ckpt runs/7-1_stage2_finetune/checkpoints/step_001503232.pt --level 7-1 --episodes 20 --seed 2026
```

Thí nghiệm đối chứng (Ablation $\gamma=0.90$ vs $\gamma=0.99$, 2 seed/cấu hình): `runs/ablation/gamma090_seed{1,2}/`, `runs/ablation/gamma099_seed{1,2}/` và tổng hợp phần cứng/SPS tại `runs/metadata_summary.json`.

---

## Hướng dẫn cài đặt và sử dụng (kho mã gốc)

## Cài đặt

Cần Python 3.10–3.12 và trình biên dịch C++ (để cài `nes-py`).

```bash
python -m venv .venv && source .venv/bin/activate      # hoặc: uv venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # bỏ --index-url nếu dùng GPU
pip install -e .
pytest -q          # ban đầu hầu hết bài kiểm tra báo lỗi NotImplementedError
```

Trên Colab: `!pip install -q -e .` trong thư mục dự án.

## Cấu trúc

| Tệp | Vai trò | Cần viết? |
|---|---|---|
| `mario_ppo/wrappers.py` | FrameSkip, GrayResize, ScalarizeReward (+ wrapper riêng của nhóm) | **TODO** |
| `mario_ppo/model.py` | Mạng actor-critic | **TODO** |
| `mario_ppo/ppo.py` | GAE, mất mát PPO, vòng cập nhật | **TODO** |
| `mario_ppo/env.py` | Chuỗi wrapper, chỗ thêm mẹo huấn luyện | có sẵn |
| `mario_ppo/train.py` | Vòng huấn luyện, nhật ký, checkpoint, video | có sẵn |
| `mario_ppo/evaluate.py` | Script đánh giá dùng để chấm | có sẵn, không sửa |
| `configs/default.yaml` | Cấu hình mặc định | sửa tùy ý |
| `tests/` | Bài kiểm tra công khai | |

Gợi ý thứ tự: `test_wrappers` → `test_model` → `test_gae` → `test_ppo` → `test_pipeline`.

```bash
pytest -q tests/test_gae.py          # một nhóm bài kiểm tra
pytest -q -k frameskip               # theo tên
```

## Huấn luyện

```bash
python -m mario_ppo.train                                        # 1-1, cấu hình mặc định
python -m mario_ppo.train level=1-4 algo.total_steps=8000000 seed=2
python -m mario_ppo.train algo.num_envs=8 run_dir=runs/thu-nghiem # máy ít lõi
python -m mario_ppo.train resume=runs/1-1/<run>/checkpoints/step_002000000.pt
```

Mỗi lần chạy ghi vào `runs/<màn>/<thời điểm>/`:

| Tệp | Nội dung |
|---|---|
| `config.yaml` | cấu hình đã dùng |
| `progress.csv` | mỗi lần cập nhật: sps, lr, policy_loss, value_loss, entropy, approx_kl, clipfrac, ep_return, x_pos, flag_rate (100 lượt gần nhất) |
| `evals.csv` | mỗi checkpoint: flag_rate của 5 lượt đánh giá |
| `checkpoints/step_*.pt` | trọng số, optimizer, số bước, cấu hình |
| `videos/step_*.mp4` | lượt tốt nhất ở mỗi checkpoint |

## Đánh giá (giống hệt cách chấm)

```bash
python -m mario_ppo.evaluate --ckpt runs/1-1/<run>/checkpoints/step_003000000.pt --level 1-1 --episodes 20 --seed 2026 --out ket-qua-1-1.json --video 1-1.mp4
```

## Thêm mẹo huấn luyện

1. Viết wrapper mới ở cuối `mario_ppo/wrappers.py`.
2. Bật nó trong khối `if not eval_mode:` của `make_env` (`mario_ppo/env.py`), đọc tham số từ `tricks`.
3. Thêm khóa tương ứng vào mục `env:` của cấu hình, ví dụ `env.max_no_progress_steps=200`.

Mẹo đặt trong khối này không chạy khi đánh giá, nên không ảnh hưởng đến kết quả chấm.
