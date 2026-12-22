# Định vị UAV khi không có GPS bằng học sâu

Mã nguồn và notebook đã chạy của đồ án (HCMUT, Khoa Khoa học Ứng dụng, ngành Khoa học dữ liệu).
Mọi thí nghiệm chạy trên Kaggle (2 GPU Tesla T4). Các notebook có hậu tố `_run` là bản đã chạy, giữ nguyên output; các con số trong báo cáo lấy từ những output này.

## Cấu trúc

| Thư mục | Nội dung | Chương báo cáo |
|---|---|---|
| `denseuav/round1/` | Baseline DenseUAV (repo gốc, commit `b8de187`) đã sửa để chạy trên Kaggle: `train_kaggle.py`, tái lập Bảng V–VII, CT1–CT3 đợt 1; `notebooks/baseline01`, `baseline05v2` là hai lần chạy cùng cấu hình | 2–4, 11 |
| `denseuav/round2/notebooks/` | Đợt 2: `baselinetest03` (tái lập), `baseline06`, `06v3`, `06v2` (đợt A–C), `baselin07`, `07b` (đợt D, ViT-B), `baseline08v4` ($W$ ngữ nghĩa CLIPSeg), `baseline09` / `baseline09onkag` (tầng 2, 2-fold, McNemar), `tang1_val_denseuav` (chọn lại tầng 1 trên campus kiểm định), `hsd_denseuav` (chạy lại HSD của Li và cs., 2026; bản `_run` là phiên cuối) | 4, 5, 8, 11 |
| `denseuav/round2/scripts/` | Kiểm tra ví dụ tính tay và vẽ hình | 5, 8 |
| `feature1/notebooks/` | `tier11`, `tier12`: tái lập bài Feature 1 trên Inria và AIRS; `inria_segmentation_train`: huấn luyện mạng phân đoạn (`seg.pt`); `airs_wplus`, `inria_wplus`, `airs_vote`: phương pháp $W^+$ (kèm bản `_run`) | 7, 9 |
| `feature1/lean/` | `Feature1.lean` (44 định lý về bài báo), `Feature1Plus.lean` (43 định lý của $W^+$), `Feature1PlusModel.lean` (20 định lý cho mô hình toán của $W^+$), Lean 4.36.0 + Mathlib v4.36.0; `Feature1Vertex.lean` (92 định lý: đỉnh lệch làm đổi vector $W$ bao nhiêu), Lean 4.37.1 + Mathlib v4.37.1 | 6, 9, 14 |
| `extensions/` | `build_notebooks.py` sinh các notebook trong `extensions/notebooks/`, cùng `tang1_val_denseuav` và `hsd_denseuav`; các tệp `dry_run_*.py` kiểm tra mã trên dữ liệu giả; `gate_extra.py` tính thêm các số đuôi sai số từ `per_frame.csv` của `gate_visloc`; `primary1_dino.py` tính kết quả chính 1 của `gate_dino_visloc` (DINOv2 so với ViT-B) từ `per_frame.csv` của hai lần chạy; `mirror_extra.py` tính thêm các số của `mirror_visloc` từ `per_frame.csv` | 8, 10, 12, 13 |
| `extensions/notebooks/` | `f1_paper_denseuav`, `wplus_denseuav`, `mask_wplus_denseuav` (trên patch token / mặt nạ DenseUAV), `wplus_campus_denseuav` ($W^+$ giữ nguyên tham số trên 9 campus của tập train), `wplus_variants_denseuav` (biến thể phiếu bầu trên 9 campus đó), `onew_diff_denseuav` (một $W$ tại tâm ảnh với cùng token vi sai), `diff_test_denseuav` (hai cấu hình cố định, chấm một lần trên tập test), `wplus_visloc` (ảnh bay thật UAV-VisLoc), `gate_visloc` (cổng tin cậy: khi nào tin $W^+$, khi nào giữ vị trí thô), `dino_visloc` (lần thử: patch token DINOv2 so với ViT-B trên UAV-VisLoc), `gate_dino_visloc` ($W^+$ và cổng tin cậy trên DINOv2, mọi ảnh), `mirror_visloc` (cổng không cần nhãn: so số phiếu của ảnh với ảnh lật gương) | 8, 10, 12, 13 |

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
3. Notebook trong `extensions/notebooks/` được sinh lại bằng `python extensions/build_notebooks.py extensions/notebooks`; sửa file này thay vì sửa trực tiếp `.ipynb`.

Kiểm tra Lean: dán `feature1/lean/*.lean` vào https://live.lean-lang.org hoặc biên dịch trong một project Mathlib v4.36.0 (`Feature1Vertex.lean`: v4.37.1).

## Giấy phép

Mã trong `denseuav/round1/baseline/` lấy từ [DenseUAV](https://github.com/Dmmm1997/DenseUAV), giấy phép Apache-2.0 (xem `baseline/LICENSE`). Phần tự kiểm trong `hsd_denseuav` chép vài vòng lặp từ mã công bố của HSD (Apache-2.0).
