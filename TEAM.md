# LAB 21 · Nhóm

Tên nhóm: cá nhân (nhóm 1 người) · Lớp: L3A · Repo: K5-L3A-Track3-Day21-NguyenMinhThong-2A202603637-LoRASFT

| STT | Họ và tên | MSSV | Vai trò | Đã nộp link LMS |
|---|---|---|---|---|
| 1 | Nguyen Minh Thong (trưởng nhóm) | 2A202603637 | Làm toàn bộ CP1–CP4 | chưa |

# Cá nhân

## NguyenMinhThong-2A202603637

- Checkpoint đã làm: CP1, CP2, CP3, CP4 · Bonus đã làm: export với `--no-template-kwargs`; train cả hai contract; `q_proj,v_proj` so với all-linear ở step 40. Không làm: micro-sweep rank × lr
- Đã làm gì: Chạy các checkpoint trên MacBook M1 16 GB (không có GPU CUDA) cùng trợ lý AI Claude Code. Vì máy quá chậm với script gốc, vòng train được viết lại để tính phần prompt chung một lần mỗi step (`steps/2_train_fast.py`, có `--selfcheck` so loss và gradient với cách gốc), và phần chấm chạy qua llama-server (`--backend gguf`) cho cả base lẫn adapter. Mọi con số trong REPORT lấy từ `results/`.
- Đóng góp: 100%
