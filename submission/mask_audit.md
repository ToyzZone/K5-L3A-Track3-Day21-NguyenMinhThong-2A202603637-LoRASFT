# Mask audit · A-0002 · decision 3/4

Người dùng: Lo lx-0260 bi tre, doi sang xe khac phu hop giup toi.

## Phần được tính loss (37 / 1194 token)

```text
<tool_call>
{"name": "assign_vehicle", "arguments": {"shipment_id": "LX-0260", "vehicle_id": "XL-89"}}
</tool_call><|im_end|>
```

## Phần bị loại khỏi loss (trích)

```text
"customer_id": "C-002", "origin_hub": "CT1", "dest_city": "Cần Thơ", "status": "in_transit", "cold_chain": 0, "weight_kg": 1800, "promised_date": "2027-03-13", "vehicle_id": "XL-90"}
</tool_response><|im_end|>
<|im_start|>assistant
<tool_call>
{"name": "find_vehicles", "arguments": {"hub": "CT1", "vehicle_type": "truck", "min_capacity_kg": 1800}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
[{"vehicle_id": "XL-89", "type": "truck", "capacity_kg": 3000}, {"vehicle_id": "XL-87", "type": "truck", "capacity_kg": 5000}]
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>


```

| Kiểm tra | Kết quả |
|---|---|
| Tool result có bị tính loss không | False |
| Prompt lúc inference là prefix của text training | True |
| Số token supervised theo mode | {'decision': 37, 'all-assistant': 106, 'everything': 1194} |
| Render cả trajectory: số lượt có prefix đúng | 1/4 |

## Nhận xét của bạn

1. **Chỉ quyết định cuối mang loss.** Trong dòng này chỉ có 37 / 1194 token (3,1%) được tính loss: đúng một khối `<tool_call>…assign_vehicle…</tool_call>` và token dừng `<|im_end|>`. Toàn bộ phần còn lại là context, model nhìn thấy nhưng không bị chấm: system prompt với 5 luật, schema của 6 tool, câu của người dùng, hai lượt gọi tool trước đó (`get_shipment`, `find_vehicles`), kết quả của chúng, và cả khối `<think>` rỗng do generation prompt tự viết.
2. **Tool result bị loại vì đó là lời của database, không phải lời của model.** Lúc inference, danh sách xe hay trạng thái lô luôn do tool trả về; nếu tính loss lên phần đó thì model được dạy tự viết ra observation, tức là bịa `vehicle_id` hoặc bịa trạng thái thay vì gọi tool rồi chờ. Bảng kiểm tra xác nhận `Tool result có bị tính loss không = False`.
3. **Mode `everything` làm loãng tín hiệu khoảng 32 lần.** Cả 1194 token đều mang loss, nên 97% gradient dồn vào việc chép lại system prompt, schema và tool result (gần như giống nhau ở mọi dòng), và kiểm tra `tool results supervised?` chuyển thành `True`. Loss vẫn sẽ giảm đẹp, nhưng giảm vì model thuộc lòng phần context chứ không phải vì chọn đúng tool.
4. **Mode `all-assistant` (106 token) cũng không an toàn.** Dòng "render cả trajectory: 1/4" cho thấy khi render nguyên trajectory, chỉ lượt assistant cuối có prompt lúc inference là prefix của text training; ba lượt trước không có khối `<think>` rỗng mà generation prompt luôn chèn vào. Học trên các lượt giữa là học sau một prefix model không bao giờ gặp khi chạy thật, vì vậy pipeline tách mỗi quyết định thành một dòng riêng (4 quyết định thành 4 dòng).
5. **`<|im_end|>` nằm trong phần được tính loss**, nên model học cả việc dừng sau đúng một tool call (luật 5: mỗi bước một tool). Kiểm tra `Prompt lúc inference là prefix của text training = True` bảo đảm thứ được chấm ở bước 3 đúng là thứ được train ở bước 2.
