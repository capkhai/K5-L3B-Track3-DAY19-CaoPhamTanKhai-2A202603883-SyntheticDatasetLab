# Team

LAB 19 · Dataset từ environment của bạn. Nhóm 1–3 người · 105 phút trong buổi · nộp 12:45–13:00.

Hai phần: **environment** (task + verifier) và **dataset** (sinh → chấm → lọc). Nộp ba thứ: code, dataset, README một trang. Cách chấm: [RUBRIC.md](RUBRIC.md).

## Thông tin nhóm

- Tên nhóm (`TenNhom`, không dấu, không khoảng trắng): `CaoPhamTanKhai`
- Lớp: `L3B`
- Nơi nộp (repo, notebook hoặc thư mục; hình thức tự do, miễn người khác mở ra và hiểu được): Repo hiện tại (`K5-L3B-Track3-DAY19-CaoPhamTanKhai-2A202603883-SyntheticDatasetLab`)
- Task nhóm chọn: **Mini Sokoban** (lưới 6×6–7×7, 2–3 thùng, có bộ giải tham chiếu BFS và strict verifier)

## Thành viên

| STT | Họ và tên | MSSV | Vai |
| --: | --------- | ---- | --- |
|   1 | Cao Phạm Tấn Khải | 2A202603883 | Toàn bộ (Environment, Verifier & Red-team, Dataset & README) |
|   2 | | | |
|   3 | | | |

## Cá nhân

## CaoPhamTanKhai-2A202603883

### Phần việc phụ trách

Phụ trách cả Phần 1 (environment, BFS solver, strict verifier, red-team suite) và Phần 2 (hiệu chỉnh độ khó, sinh/chấm/lọc dataset qua OpenRouter, kiểm chứng số liệu và viết README):
- `sokoban_env.py`
- `verifier.py`, `redteam_verifier.py`
- `generate_dataset.py`, `evaluate_stats.py`
- `data/`, `data_pilot/`, `data_2box_mixed/`, `README.md`

### Đóng góp cụ thể

- **Task & Verifier:** Dựng `SokobanEnv` (`reset`, `step`, `render`) với BFS đảm bảo 100% seed có lời giải tối ưu. Verifier parse chặt đúng 1 thẻ `<moves>...</moves>`, chạy lại từng bước trên môi trường sạch, từ chối mọi nước đi trái luật (đụng tường, đẩy vào tường, đẩy 2 thùng), vượt `max_steps`, hoặc token không hợp lệ.
- **Ca đã thử lừa (Red-team):** So sánh `naive_verifier_v0` và `verify_solution` trên 6 kiểu tấn công (tự khai PASS, nhồi 3 thẻ `<moves>`, đụng tường trượt, vượt `max_steps`, chèn token `TELEPORT`, thẻ rỗng) + 1 control + 1 màn vô nghiệm. `Naive v0` bị lừa 5/6 ca; bản vá `Strict v1` chặn 6/6 ca và vẫn chấm PASS lời giải BFS.
- **Dataset:** Chạy pilot (`1200` token → phát hiện 14/16 FAIL do cắt chữ), chạy Run 1 2-thùng (`73/80` PASS = 91.2% → quá dễ), sau đó nâng lên `expert` 3 thùng (`7×7`, tối ưu 18–30 bước, `max_tokens=4500`): sinh **80** rollout (20 task × 4 lượt) bằng `anthropic/claude-haiku-5.5`, giữ **37** mẫu PASS (`46.2%`), loại **43** mẫu FAIL (`38` do chạm trần `4500` token với `finish_reason="length"`, `5` do `INCOMPLETE:2/3_BOXES_ON_TARGET`), tạo được **11** cặp DPO từ 11/20 task có cả PASS lẫn FAIL.
- **AI coding assistant:** Có sử dụng Antigravity để hỗ trợ viết code, thiết kế test red-team và soạn tài liệu; mọi kết quả và số liệu đều được chạy thật và kiểm chứng độc lập bằng script.

### Bằng chứng

- File code & dataset: `sokoban_env.py`, `verifier.py`, `redteam_verifier.py`, `generate_dataset.py`, `evaluate_stats.py`, `data/raw_rollouts.jsonl`, `data/dataset_kept.jsonl`, `data/dataset_rejected_samples.jsonl`, `data/dpo_pairs.jsonl`.
- Lệnh kiểm chứng lại red-team: `python redteam_verifier.py`
- Lệnh chấm lại toàn bộ dataset và tính lại số liệu (xác nhận `0/80` sai lệch): `python evaluate_stats.py --input data/raw_rollouts.jsonl`
- Phần chưa thực hiện: Chưa chạy rollout multi-turn từng bước tương tác và chưa train thử SFT/DPO trên dataset thu được (đã ghi rõ trong mục Giới hạn của `README.md`).
