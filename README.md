# Định vị UAV khi không có GPS bằng học sâu

Mã nguồn và notebook đã chạy của đồ án (HCMUT, Khoa Khoa học Ứng dụng, ngành Khoa học dữ liệu).
Mọi thí nghiệm chạy trên Kaggle (2 GPU Tesla T4). Các notebook có hậu tố `_run` là bản đã chạy, giữ nguyên output; các con số trong báo cáo lấy từ những output này.

## Cấu trúc

| Thư mục | Nội dung | Chương báo cáo |
|---|---|---|
| `denseuav/round1/` | Baseline DenseUAV (repo gốc, commit `b8de187`) đã sửa để chạy trên Kaggle: `train_kaggle.py`, tái lập Bảng V–VII, CT1–CT3 đợt 1; `notebooks/baseline01`, `baseline05v2` là hai lần chạy cùng cấu hình | 2–5 |
| `denseuav/round2/notebooks/` | Đợt 2: `baselinetest03` (tái lập), `baseline06`, `06v3`, `06v2` (đợt A–C), `baselin07`, `07b` (đợt D, ViT-B), `baseline08v4` ($W$ ngữ nghĩa CLIPSeg), `baseline09` / `baseline09onkag` (tầng 2, 2-fold, McNemar) | 5, 9 |
| `denseuav/round2/scripts/` | Kiểm tra ví dụ tính tay và vẽ hình | 5, 9 |
| `feature1/notebooks/` | `tier11`, `tier12`: tái lập bài Feature 1 trên Inria và AIRS; `inria_segmentation_train`: huấn luyện mạng phân đoạn (`seg.pt`); `airs_wplus`, `inria_wplus`, `airs_vote`: phương pháp $W^+$ (kèm bản `_run`) | 7, 8 |
| `feature1/lean/` | `Feature1.lean` (44 định lý về bài báo), `Feature1Plus.lean` (43 định lý của $W^+$); Lean 4.36.0 + Mathlib v4.36.0 | 6, 8 |
| `extensions/` | `build_notebooks.py` sinh các notebook trong `extensions/notebooks/`; `dry_run_fake.py`, `dry_run_visloc.py` kiểm tra mã trên dữ liệu giả | 9, 10 |
| `extensions/notebooks/` | `f1_paper_denseuav`, `wplus_denseuav`, `mask_wplus_denseuav` (trên patch token / mặt nạ DenseUAV), `wplus_visloc` (ảnh bay thật UAV-VisLoc) | 9, 10 |

## Dữ liệu đầu vào trên Kaggle

- DenseUAV: `netvoych1k/denseuav`
- Checkpoint tầng 1 (ViT-B): `mutilationnqk/vitb-global`
- Inria: `sagar100rathod/inria-aerial-image-labeling-dataset`
- AIRS: `atilol/aerialimageryforroofsegmentation`
- UAV-VisLoc: `hailong1610/uav-visloc-dataset`

Notebook dùng mặt nạ nhà (`mask_wplus_denseuav`, `inria_wplus`) cần thêm output của `inria_segmentation_train` (tệp `seg.pt`).

## Chạy lại

1. Tạo notebook Kaggle, bật GPU T4 x2 và Internet, gắn các dataset ở trên.
2. Tải notebook tương ứng lên và chạy toàn bộ.
3. Notebook trong `extensions/notebooks/` được sinh lại bằng `python extensions/build_notebooks.py`; sửa file này thay vì sửa trực tiếp `.ipynb`.

Kiểm tra Lean: dán `feature1/lean/*.lean` vào https://live.lean-lang.org hoặc biên dịch trong một project Mathlib v4.36.0.

## Giấy phép

Mã trong `denseuav/round1/baseline/` lấy từ [DenseUAV](https://github.com/Dmmm1997/DenseUAV), giấy phép Apache-2.0 (xem `baseline/LICENSE`).
