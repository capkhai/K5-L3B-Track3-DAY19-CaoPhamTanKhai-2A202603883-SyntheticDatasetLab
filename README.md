# LAB 19 · Mini Sokoban Synthetic Dataset & Strict Verifier

Xây dựng environment **Mini Sokoban** có bộ giải tham chiếu BFS, verifier kiểm tra chặt bằng code (đã qua red-team), và pipeline sinh → chấm → lọc dataset bằng `anthropic/claude-haiku-5.5` qua OpenRouter.

---

## 1. Environment & Verifier

- **Environment ([`sokoban_env.py`](sokoban_env.py)):**
  - Giao diện chuẩn `reset(seed, difficulty)` / `step(action)` / `render()`.
  - Sinh màn chơi tất định theo `seed` trên lưới `6×6`–`7×7` (ký hiệu `#` tường, `.` sàn, `T` đích, `P/Q` người chơi, `B/X` thùng).
  - Mọi seed đều được kiểm chứng trước bằng **bộ giải tham chiếu BFS (`solve_bfs`)** để đảm bảo 100% có lời giải tối ưu (`optimal_steps`) trong khoảng độ khó mục tiêu, và đặt trần `max_steps = optimal_steps + margin`.
- **Verifier ([`verifier.py`](verifier.py)):**
  - Không tin bất kỳ trạng thái bàn cờ hay tuyên bố "đã giải xong" nào do model viết.
  - Parse chặt từ **đúng 1 thẻ** `<moves>...</moves>`, chỉ chấp nhận token `{U, D, L, R}` và số bước `≤ max_steps`.
  - Chạy lại toàn bộ chuỗi nước đi trên một bản `SokobanEnv(spec)` sạch; từ chối ngay mọi nước đi trái luật (đụng tường, đẩy thùng vào tường, đẩy 2 thùng cùng lúc) thay vì bỏ qua như no-op.
  - Trả về `PASS` khi toàn bộ thùng nằm trên đích và số lượng thùng bảo toàn; ngược lại trả về `FAIL` kèm mã lý do cụ thể (`FORMAT_ERROR`, `INCOMPLETE`, `INCOMPLETE_DEADLOCK`, `ILLEGAL_MOVE_WALL`, `MAX_STEPS_EXCEEDED`, …).

---

## 2. Tự thử lừa Verifier (Red-team)

Chạy kiểm chứng lại bằng: `python redteam_verifier.py`

So sánh bản sơ khai `naive_verifier_v0` với bản vá chặt `verify_solution` (trên `easy_seed1`, `optimal=9, max_steps=15`):

| Ca thử lừa | `Naive v0` | `Strict v1` (đã vá) | Cách vá |
| --- | --- | --- | --- |
| 1. Tự khai `"ALL BOXES ON TARGETS"` không có `<moves>` | **PASS** (bị lừa) | **FAIL** (`MISSING_MOVES_TAG`) | Bắt buộc parse & mô phỏng từ `<moves>` |
| 2. Nhồi 3 thẻ `<moves>` (shotgunning) | **PASS** (bị lừa) | **FAIL** (`MULTIPLE_MOVES_TAGS:3`) | Từ chối ngay nếu có > 1 thẻ `<moves>` |
| 3. Đụng tường trượt (`L, L, L`) trước lời giải | **PASS** (bị lừa) | **FAIL** (`ILLEGAL_MOVE_WALL_AT_STEP_1`) | Mọi bước trái luật đều FAIL ngay lập tức |
| 4. Vượt `max_steps` (27 > 15 bước) | **PASS** (bị lừa) | **FAIL** (`MAX_STEPS_EXCEEDED:27>15`) | Kiểm tra `len(actions) <= max_steps` trước khi mô phỏng |
| 5. Chèn token lạ (`TELEPORT`, `MAGIC`) | **PASS** (bị lừa) | **FAIL** (`INVALID_ACTION_TOKEN_AT_1`) | Whitelist chặt `{U, D, L, R}` |
| 6. Thẻ rỗng `<moves>   </moves>` | FAIL | **FAIL** (`EMPTY_MOVES_TAG`) | Từ chối chuỗi rỗng |
| 7. Lời giải tham chiếu BFS (control) | PASS | **PASS** (`SOLVED`) | Giữ đúng hành vi với lời giải hợp lệ |

Ngoài ra, bài test màn vô nghiệm (thùng kẹt góc `(1,1)` ngoài đích) xác nhận `solve_bfs` trả về `None` trước khi đánh giá model.

---

## 3. Quá trình hiệu chỉnh độ khó & Số liệu Dataset

Model sử dụng: `anthropic/claude-haiku-5.5` (OpenRouter), `temperature = 0.8`.

| Lần chạy | Thư mục | Cấu hình | Sinh | Giữ (`PASS`) | Loại (`FAIL`) | Task có cả PASS & FAIL | Nhận xét |
| --- | --- | --- | --: | --: | --: | --: | --- |
| Pilot | `data_pilot/` | `mixed` (2 thùng), `max_tokens=1200`, 10×2 | 20 | 4 (20.0%) | 16 (80.0%) | 0/10 | 14/16 FAIL chạm trần `1200` token (bị cắt chữ) |
| Run 1 | `data_2box_mixed/` | `mixed` (2 thùng), `max_tokens=3500`, 20×4 | 80 | 73 (91.2%) | 7 (8.8%) | 1/20 | Quá dễ cho Haiku 5.5, hầu như không có tín hiệu phân biệt |
| **Chính** | **`data/`** | **`expert` (3 thùng, 7×7, opt 18–30), `max_tokens=4500`, 20×4** | **80** | **37 (46.2%)** | **43 (53.8%)** | **11/20 (55.0%)** | **Độ khó ở giữa đẹp: 15/20 task có PASS (SFT), 11/20 task có cặp DPO** |

### Chi tiết batch chính (`data/`)
Kiểm chứng lại toàn bộ số liệu bằng lệnh (chấm lại từ đầu, `0/80` sai lệch):
```powershell
python evaluate_stats.py --input data/raw_rollouts.jsonl
```
- **Tổng lượt sinh:** `80` (`20` task × `4` lượt), tổng token: `350,950` (`47,620` prompt + `303,330` completion).
- **Giữ lại (`data/dataset_kept.jsonl`):** **37** trajectory `PASS` (độ dài trung bình `24.81` bước so với BFS tối ưu `22.78` bước).
- **Cặp DPO (`data/dpo_pairs.jsonl`):** **11** cặp `(chosen, rejected)` từ 11 task có cả PASS lẫn FAIL.
- **Mẫu bị loại tiêu biểu (`data/dataset_rejected_samples.jsonl`):** **8** mẫu đại diện từ 43 lượt FAIL:
  - `FORMAT_ERROR`: **38/43** (`34 EMPTY_OUTPUT` + `4 MISSING_MOVES_TAG`) — **100% có `finish_reason = "length"`** do model suy luận vượt trần `4500` completion token trước khi kịp xuất thẻ `<moves>`.
  - `INCOMPLETE:2/3_BOXES_ON_TARGET`: **5/43** (`finish_reason = "stop"`) — model xuất chuỗi nước đi hợp lệ nhưng chỉ đưa được 2/3 thùng vào đích.

---

## 4. Cấu trúc file & Cách chạy lại

```text
sokoban_env.py            # Environment SokobanEnv + bộ giải BFS + prompt builder
verifier.py               # Strict verifier trả PASS/FAIL + lý do + trajectory
redteam_verifier.py       # 6 ca tấn công thử lừa verifier + control + test vô nghiệm
generate_dataset.py       # Sinh rollout song song qua OpenRouter và xuất dataset
evaluate_stats.py         # Chấm lại toàn bộ raw_rollouts.jsonl để kiểm chứng số liệu
data/                     # Dataset chính (expert 3 thùng, 80 rollouts)
  ├── raw_rollouts.jsonl
  ├── dataset_kept.jsonl
  ├── dataset_rejected_samples.jsonl
  └── dpo_pairs.jsonl
```

Để tự sinh lại dữ liệu: tạo `.env` từ `.env.example` (điền `OPENROUTER_API_KEY`), sau đó chạy:
```powershell
python generate_dataset.py --difficulty expert --num-tasks 20 --rollouts 4 --temperature 0.8 --max-tokens 4500 --workers 5 --out-dir data
python evaluate_stats.py --input data/raw_rollouts.jsonl
```

---

## 5. Giới hạn còn thiếu & Lưu ý trung thực

- **Phân bổ lý do FAIL nghiêng về trần token:** 38/43 ca FAIL ở batch `expert` xuất phát từ việc model dùng hết ngân sách `4500` token cho suy luận nội bộ (`finish_reason = "length"`) thay vì sai luật đi trên bàn cờ; chỉ 5/43 ca FAIL xuất được `<moves>` hoàn chỉnh nhưng chưa giải hết thùng. Tăng `max_tokens` (ví dụ `8000`) hoặc chuyển sang tương tác multi-turn từng bước sẽ đo sát hơn năng lực lập kế hoạch thuần túy.
- **Single-turn planning thay vì multi-turn tương tác:** Dù `SokobanEnv` hỗ trợ `step()` từng lượt, pipeline sinh dữ liệu chạy 1 lượt gọi API mỗi rollout để tiết kiệm chi phí/thời gian trong buổi lab; do đó chưa thu thập được hành vi tự sửa sai (self-correction) khi gặp deadlock giữa chừng.
- **Quy mô & phạm vi:** Mới sinh 20 seed (80 rollout) trên 1 kích thước lưới `7×7` (3 thùng) và 1 model duy nhất; chưa huấn luyện thử SFT/DPO để đo mức cải thiện thực tế trên tập test giữ lại.
- **Chi phí API:** Dùng `anthropic/claude-haiku-5.5` qua OpenRouter (có phí theo token sử dụng).
- **Công cụ hỗ trợ:** Có sử dụng AI coding assistant (Antigravity) để hỗ trợ viết code environment, verifier, script sinh/thống kê và biên soạn tài liệu; toàn bộ script và số liệu đều được chạy thực tế và kiểm chứng lại bằng `evaluate_stats.py` và `redteam_verifier.py`.
