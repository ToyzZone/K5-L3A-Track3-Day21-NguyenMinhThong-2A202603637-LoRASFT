# LAB 21 · Báo cáo (1 trang)

Nhóm: Nguyen Minh Thong (cá nhân) · Máy: MacBook M1 16 GB, không có CUDA (train trên CPU, chấm qua llama.cpp/Metal) · Adapter: live do tôi train
Đường: LogiX · Model: Qwen/Qwen3-0.6B
Repo: K5-L3A-Track3-Day21-NguyenMinhThong-2A202603637-LoRASFT · Thành viên và đóng góp: xem `TEAM.md`
Link adapter / GGUF: https://github.com/ToyzZone/K5-L3A-Track3-Day21-NguyenMinhThong-2A202603637-LoRASFT/releases/tag/lab21-n21-lora (GitHub Release của repo) · Công cụ AI đã dùng: Claude Code (viết script phụ, chạy pipeline, soạn nháp báo cáo; mọi con số lấy từ `results/`)

## 1 · Mask audit
Trong dòng được audit (task A-0002, quyết định thứ 3) chỉ 37 / 1194 token mang loss: đúng một khối `<tool_call>…</tool_call>` và token dừng `<|im_end|>`. System prompt, schema tool, câu người dùng, các lượt gọi tool trước và mọi tool result đều bị mask, vì tool result là lời của database: tính loss lên nó là dạy model tự bịa observation. Mode `all-assistant` (106 token) và `everything` (1194 token) bị loại vì chỉ lượt assistant cuối có prompt lúc inference là prefix của text training.

## 2 · Train
Config: r = 16, α = 32, target `all-linear`, lr 2e-4, 1 epoch (130 step, batch hiệu dụng 8), 10 092 544 tham số train · rows: 1040 · thời gian: 146.9 phút.
Dữ liệu: 1058 trajectory → 782 sau khi lọc verdict → 727 sau khử trùng → 1040 dòng (mỗi quyết định một dòng); 3.08% token mang loss. Split theo `task_id`: 360 task train + 60 task dev mỗi contract, không trajectory nào thuộc task dev và 0/60 câu hỏi dev trùng với train (`results/heldout_check.json`).
Loss trung bình 5 step đầu là 0.5105, xuống dưới 0.05 từ step 22 và trung bình 10 step cuối là 0.0015. Loss chỉ đo việc đoán đúng token của quyết định khi các bước trước đã đúng sẵn (teacher forcing) trên dữ liệu train, nên nó không nói model có đi hết một episode nhiều bước trên task chưa thấy hay không; kết luận phải lấy từ bước 3.
Khác script gốc: máy không train được bằng `steps/2_train.py` trong thời gian cho phép, nên tôi dùng `steps/2_train_fast.py` (cùng dữ liệu, cùng mask, cùng optimizer và lịch lr; phần prompt chung của các dòng trong một step chỉ tính một lần; `--selfcheck` trên 3 dòng thật cho loss 0.996202 so với 0.996201 và gradient lệch tương đối 1.91e-05, `results/train_fast_selfcheck.txt`). Hai điểm lệch: mỗi step chỉ chứa dòng của một contract, và dropout của LoRA trên phần prompt chung lấy mẫu một lần mỗi step thay vì mỗi dòng.

## 3 · Base vs adapted trên cùng dev task / benchmark item IDs (k = 3)

| | prompt | pass^k | tokens / solved |
|---|---|---|---|
| base | zero | 0.07 | 15618 |
| base (prompt tốt nhất) | few | 0.25 | 13751 |
| base | many | 0.23 | 28242 |
| adapted | zero | 1.00 | 3396 |
| regression: contract còn lại (SQL, few) | base → adapted | 0.07 → 0.28 | |

Cả sáu run chấm trên cùng 60 task dev mỗi contract, k = 3, temperature 0.7, nhãn `live`. Base được thử cả ba prompt của lab (zero, few, many); few thắng theo pass^3 nên là baseline. Vì transformers quá chậm trên máy này, cả base lẫn adapter đều được chấm qua llama-server trên file GGUF f16 (cùng một đường cho hai bên).

Kết luận: trên contract tool, train thắng prompt mạnh nhất của base (pass^3 1.00 so với 0.25) và rẻ hơn khoảng 4 lần tính theo token cho mỗi task giải được (3396 so với 13751), vì adapter không cần ví dụ trong prompt và không bỏ dở task nào. Đổi lại là 146.9 phút train và một adapter chỉ chuyên cho contract này: ở cả 60 task, ba lần chạy của adapter cho cùng số lượt và cùng số token, tức model gần như tất định, nên k = 3 không cho thêm thông tin về độ ổn định. Trên SQL (không train, cùng prompt few-shot) pass^3 không giảm mà tăng 0.07 → 0.28, nhưng tôi không coi đó là "giỏi SQL hơn": số lần sai format giảm từ 74 xuống 8 trên 180 lần chạy, còn số lần chạy được nhưng ra kết quả lệch lại tăng từ 66 lên 98. Adapter học được thói quen trả đúng một khối rồi dừng, và thói quen đó lan sang SQL.

## 4 · Export
| file | MB | pass^k |
|---|---|---|
| trước export (HF) | — | 0.95 |
| n21-f16.gguf | 1198.2 | 1.00 |
| n21-Q8_0.gguf | 639.4 | 1.00 |
| n21-Q4_K_M.gguf | 396.7 | 1.00 |

Bốn dòng chấm trên cùng 20 task dev đầu tiên, k = 3 (`results/export.json`; dòng HF là adapter chạy bằng transformers trên CPU, `results/bonus/preexport-hf-tool-zero.json`). Export không làm mất gì đo được trên lát này: f16, Q8_0 và Q4_K_M đều giữ pass^3 = 1.00 trong khi file nhỏ đi khoảng 3 lần (1198.2 → 396.7 MB). Dòng HF thấp hơn (0.95) vì một task (A-0036) trượt 2/3 lần chạy; với 20 task thì một task đã là 0.05, nên tôi coi hai engine ngang nhau chứ không kết luận GGUF tốt hơn. Chat template nằm trong GGUF (`template_in_gguf: true`) và llama-server dùng nó qua `--jinja`; nhưng template chưa đủ, client vẫn phải gửi `enable_thinking=false` (mục 6).

## 5 · Điều chúng tôi chưa chắc
- 60 task dev, k = 3, một seed train, một lần chạy cho mỗi cấu hình: chênh lệch nhỏ (vài task) không có ý nghĩa; chỉ khoảng cách 0.25 → 1.00 là đủ lớn để tin.
- Task dev sinh từ cùng bộ sinh với train (cùng họ task, khác `task_id` và khác câu chữ), nên 1.00 là điểm trong phân phối; tôi chưa đo yêu cầu viết kiểu khác hay tool mới.
- Bước 3 đo "model như llama.cpp phục vụ" chứ không phải transformers; điểm transformers chỉ có trên lát 20 task ở bước 4.
- Base chỉ được thử ba prompt có sẵn của lab (zero, few, many); một prompt viết tay tốt hơn có thể thu hẹp khoảng cách. Run many chạy riêng sau bước 3 (`steps/bonus_eval.py`, llama-server 2 slot thay vì 4), cùng task, cùng k.
- Kết quả SQL tăng chủ yếu nhờ format, và bài regression này chỉ có 60 task của một contract: nó không loại trừ việc adapter làm hỏng các khả năng khác của model (mục 6 thêm một benchmark thứ ba, nhưng base gần chạm sàn ở đó).

## 6 · Bonus (ngoài phần 1 trang)
**Export không gửi `enable_thinking=false`** (`--no-template-kwargs`, cùng 20 task, `results/bonus/no-template-kwargs-export.json`): pass^3 tụt 1.00 → 0.30 (f16) và 1.00 → 0.35 (Q4_K_M), không có lỗi nào được báo. Ở f16, 28/60 lần chạy kết thúc với "không có câu trả lời cuối", trong đó 21 lần dừng ngay lượt đầu sau đúng 160 token, tức chạm giới hạn token của một lượt. Cả 8 task cần từ 3 lượt trở lên đều 0/3; chỉ các task 2 lượt còn qua. Nguyên nhân: thiếu tham số này thì template mở chế độ thinking; gửi thử một lượt đầu của task A-0044 (`results/bonus/no-template-kwargs-probe.json`), model viết 145 token trong đó có 522 ký tự suy nghĩ trước khi gọi tool, so với 28 token khi có tham số. Adapter được train với prompt non-thinking, nên file GGUF không hỏng gì cả: chỉ cách gọi lệch với lúc train, và ngân sách token bị tiêu vào phần suy nghĩ.

**Train cả hai contract** (`--contracts tool sql`: 1407 dòng, 176 step, 108.5 phút, cùng hyperparameter). pass^3 trên cùng 60 task / item, k = 3, file trong `results/bonus/`:

| adapter | tool zero | SQL zero | SQL few | orders zero (không ai train) |
|---|---|---|---|---|
| base | 0.07 | 0.00 | 0.07 | 0.08 |
| chỉ tool (`n21-lora`) | 1.00 | 0.00 | 0.28 | 0.08 |
| tool + SQL (`n21-both`) | 0.77 | 0.88 | 0.73 | 0.10 |

Khi SQL đã nằm trong dữ liệu train thì dòng SQL không còn là regression check, nó thành điểm của một contract được train (0.00 → 0.88). Regression lúc đó phải đo trên thứ không adapter nào được train: tôi dùng benchmark trích đơn hàng ra JSON (60 item đầu của `examples/free/orders.jsonl`, sinh lại được bằng `examples/free/make_orders.py`; zero-shot). Ba model cho 0.08 / 0.08 / 0.10 và cả 180/180 câu trả lời của mỗi model vẫn đúng dạng JSON (`results/bonus/orders_check.json`), tức không thấy dấu hiệu hỏng. Giới hạn: base gần chạm sàn ở benchmark này (pass^1 0.14), nên nó chỉ bắt được kiểu hỏng nặng (adapter trả tool call thay vì JSON), không bắt được suy giảm nhỏ. Cái giá đo được rõ hơn nằm ở contract cũ: adapter chung chỉ đạt 0.77 trên tool so với 1.00 của adapter chỉ-tool, và 25/28 lần trượt rơi vào các task cần 4–5 lượt. Với một seed, tôi chưa tách được đó là do SQL chen vào hay do dao động giữa các lần train.

**`q_proj,v_proj` so với all-linear ở số tham số tương đương** (r = 70, α = 140 cho 10 035 200 tham số; all-linear r = 16 có 10 092 544). Vì thời gian, hai bản được so ở step 40 của cùng lịch 130 step: cùng dữ liệu, cùng thứ tự, cùng lr; bản all-linear là checkpoint step 40 của lần train chính. Cùng 60 task, k = 3 (`results/bonus/*-step40-*.json`, loss từ `train_meta`):

| target | tham số | loss TB step 36–40 | tool zero pass^3 | SQL few pass^3 |
|---|---|---|---|---|
| all-linear, r = 16 | 10 092 544 | 0.0397 | 0.85 | 0.28 |
| q_proj,v_proj, r = 70 | 10 035 200 | 0.0268 | 0.67 | 0.08 |

Cùng số tham số và cùng số step, bản chỉ-attention thua 0.18 trên tool (11 task) dù loss train không cao hơn: thêm một lần loss không dự báo được pass^k. Hướng này khớp với "LoRA Without Regret": gắn LoRA vào mọi lớp, nhất là MLP, tốt hơn chỉ gắn vào attention, kể cả khi tăng rank cho bằng số tham số. Giới hạn: một seed, và đo ở 31% epoch chứ không phải cuối train, nên tôi tin hướng chứ chưa tin độ lớn của khoảng cách.

Micro-sweep rank × learning rate: không làm (mỗi lần train trên máy này mất hơn 1.5 giờ).
