# Kết quả bước 3

| run | contract | mode | pass^1 | pass^k | format | prompt tok/call | tok/solved | label |
|---|---|---|---|---|---|---|---|---|
| base-tool-zero | tool | zero | 0.11 | 0.07 | 1.00 | 947 | 15618 | live |
| base-tool-few | tool | few | 0.29 | 0.25 | 1.00 | 1919 | 13751 | live |
| base-sql-few | sql | few | 0.22 | 0.07 | 0.59 | 471 | 2327 | live |
| adapted-tool-zero | tool | zero | 1.00 | 1.00 | 1.00 | 1056 | 3396 | live |
| adapted-sql-few | sql | few | 0.34 | 0.28 | 0.96 | 471 | 1508 | live |

```json
{
 "trained_contract": "tool",
 "best_base_prompt": "few",
 "k": 3,
 "pass_k": {
  "base_best": 0.25,
  "adapted": 1.0
 },
 "tokens_per_solved": {
  "base_best": 13751,
  "adapted": 3396
 },
 "regression": {
  "contract": "sql",
  "base": 0.0667,
  "adapted": 0.2833,
  "delta": 0.2166
 }
}
```
