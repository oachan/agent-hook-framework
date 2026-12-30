# wrap middleware 封裝實驗

對應 [issue #8](https://github.com/oachan/agent-hook-framework/issues/8)「研究與實驗」第 3 項。

結論：只靠前後 Hook 無法完整保留 wrap 語義。`ToolRetryMiddleware` 這類「重複呼叫單一工具」的 middleware 可以原封不動放進 Tool，呼叫次數、副作用與最後的錯誤訊息都和原生相同。需要暫停、圖狀態或 `Command` 的工具則應保留原 runtime。包住模型呼叫的 middleware 可以放進註冊的模型，備援模型值得這樣做，重試則不需要。

## 做法

- **多次呼叫**：選 `ToolRetryMiddleware`，設定最多重試 2 次，不等待。
- **跳過**：`ToolRetryMiddleware` 不會跳過 handler，所以用同一掛點的 `LLMToolEmulator` 作反例。
- **工具**：模擬扣款，分開計算進入次數與寫入次數。「回覆遺失」是先寫入再失敗，「連線被拒」是寫入前失敗。
- **原生**：本機 Deep Agents 0.7.53、LangChain 1.7.0。**封裝後**：`agent.profile()`，使用真實 Temporal 與 PostgreSQL。
- 模型是固定腳本，只驗證呼叫次數與資料流，不代表真實模型的反應。

「模型」欄包含最後作答的那次。`before`／`after` 是另外掛上的計數 Hook 被執行的次數。

## 多次呼叫

前兩次回覆遺失，第三次成功：

| 做法 | 模型 | 工具進入 | 寫入 | before／after | 結果 |
| --- | --- | --- | --- | --- | --- |
| 原生 | 2 | 3 | 3 | 3／1 | 成功 |
| middleware 放進 Tool | 2 | 3 | 3 | 1／1 | 成功 |
| 只有 Hook，一般工具 | 1 | 1 | 1 | 1／0 | `RunOutcomeUnknown`，任務結束 |
| 不用 wrapper，`idempotent=True` | 2 | 3 | 3 | 3／1 | 成功，重試由 Temporal 執行 |

改成「連線被拒」時，成功的各列寫入都是 1，只有 Hook 的一列是 0，其餘數字相同。

每次都失敗：

| 做法 | 模型 | 工具進入 | 寫入 | before／after | 結果 |
| --- | --- | --- | --- | --- | --- |
| 原生 | 2 | 3 | 3 | 3／0 | 模型收到「failed after 3 attempts」錯誤並繼續 |
| middleware 放進 Tool | 2 | 3 | 3 | 1／1 | 與原生相同的錯誤文字 |
| 不用 wrapper，`idempotent=True` | 1 | 3 | 3 | 3／0 | `ToolFailed`，任務結束，模型沒有機會處理 |

- **原生重試不防重複寫入**。回覆遺失時會寫入 3 次，封裝後同樣如此。這是保留下來的行為，不是封裝造成的。
- **兩層重試會相乘**。Tool 內重試用 `on_failure="error"`，又標成 `idempotent=True` 時，工具進入 9 次、寫入 9 次。包了重試的 Tool 應維持預設的 `idempotent=False`，此時是 3 次。
- **不在重試條件內的錯誤**：兩邊都只呼叫 1 次就結束任務。原生拋出原本的例外，封裝後是 `RunOutcomeUnknown`。

## 跳過 handler

| 做法 | 模型 | 工具進入 | 寫入 | 結果 |
| --- | --- | --- | --- | --- |
| 原生 `LLMToolEmulator` | 2，另加模擬用 1 次 | 0 | 0 | 模型收到模擬結果 |
| middleware 放進 Tool | 2，另加模擬用 1 次 | 0 | 0 | 相同 |
| `before_tool` 拋出錯誤 | 1 | 0 | 0 | `HookFailed`，任務結束，無法改回傳替代結果 |
| `after_tool` 改寫結果 | 2 | 1 | 1 | 模型看到替代結果，但副作用已發生 |
| `before_tool` 改呼叫替身工具 | 2 | 0 | 0 | 模型收到替身的結果 |

最後一列要把替身工具也放進 Profile，參數相容，並用 `before_model` 對模型隱藏。所以它是 Hook 加 Tool，不是單靠 Hook。

## 為什麼前後 Hook 不夠

1. **Hook 拿不到 handler**。前後 Hook 只收到資料，無法決定呼叫 0 次或 N 次。
2. **工具拋出例外時不會執行 `after_tool`**，Hook 看不到要重試的錯誤。
3. 工具以 `ToolError` 回報失敗時，`after_tool` 看得到。實測 Hook 可以自己匯入工具函式再呼叫，總共寫入 3 次並成功，但執行環境只記得 1 次呼叫。重跑的部分也繞過參數檢查與其他 Hook，而且 `after_tool` 沒有參數，要另外暫存。這等於把 handler 搬進 Hook，不建議。

## 保留原 runtime 的代價

工具本身會暫停等待人工確認時：

| 做法 | 工具進入 | 寫入 | 結果 |
| --- | --- | --- | --- |
| 原生 | 1 | 0 | 暫停 |
| middleware 放進 Tool | 3 | 0 | 沒有圖，暫停變成一般錯誤並被重試 |
| Tool 內執行完整 Deep Agents | 1 | 0 | 內層暫停，但外層任務繼續並結束，沒有恢復入口 |

把完整的 Deep Agents 放進 Tool，可保留內層的重試次數與錯誤，代價如下：

| 項目 | 代價 | 依據 |
| --- | --- | --- |
| 模型呼叫 | 本案例由 2 次變成 4 次，內層每一輪都是額外呼叫 | 實測 |
| 紀錄 | 外層只保存 4 則訊息，看不到內層對話與重試 | 實測 |
| Hook | 外層 Hook 只在整個委派前後各執行一次。內層要另外掛 | 實測 |
| 狀態 | 內層預設用記憶體 checkpoint，Worker 停止即遺失。要恢復須自備持久 checkpointer、thread ID 與恢復入口 | 程式推論 |
| 中斷 | 整個委派是一個步驟，只嘗試一次。中途中斷時結果未知，已完成的內層呼叫無法接續 | 程式推論 |
| 部署 | Worker 要安裝並鎖定 Deep Agents 版本 | 程式推論 |

## 包住模型呼叫的 middleware

Tool 包不到外層的模型呼叫，但 `@agent.model` 註冊的模型可以。實驗寫一個約 25 行的模型包裝，在裡面執行未修改的 `ModelRetryMiddleware` 與 `ModelFallbackMiddleware`，Agent 迴圈不變。

| 情況 | 做法 | 模型呼叫 | before／after | 結果 |
| --- | --- | --- | --- | --- |
| 前兩次失敗 | 原生重試 | 3 | 3／1 | 成功 |
| | 重試放進模型 | 3 | 1／1 | 成功 |
| | 不用 middleware | 3 | 3／1 | 成功，由 Temporal 重試 |
| 持續失敗 | 原生重試 | 3 | 3／0 | 錯誤訊息成為答案 |
| | 重試放進模型 | 3 | 1／1 | 錯誤訊息成為答案 |
| | 重試放進模型，`on_failure="error"` | 9 | 3／0 | `ModelFailed`，兩層重試相乘 |
| | 不用 middleware | 3 | 3／0 | `ModelFailed` |
| 主模型持續失敗 | 原生備援 | 主 1、備援 1 | 2／1 | 成功 |
| | 備援放進模型 | 主 1、備援 1 | 1／1 | 成功 |

- **重試不必再包**：執行環境已經會重試模型步驟。預設的 `on_failure="continue"` 還會讓失敗看起來像正常答案。
- **備援有用，但 Hook 不知道換了模型**：Hook 依主模型的能力準備請求。實測主模型支援圖片、備援不支援時，Hook 只看到前者。備援模型的能力應與主模型相同。
- **`Command` 會遺失**：原生的 middleware 可以在模型或工具回應時一併修改圖狀態。封裝後模型的回答與工具的結果都還在，狀態修改沒有地方存放。

## 判定

| 行為 | 判定 | 最低需求 |
| --- | --- | --- |
| 重試次數、副作用、用盡後的錯誤 | 完整保留 | middleware 放進 Tool |
| 每次重試都經過 Hook | 無法保留 | 原生把重試放在 Hook 外層。放進 Tool 後 Hook 只看到一次 |
| 跳過並回傳替代結果 | 完整保留 | middleware 放進 Tool，或 Hook 加替身工具 |
| 一個 middleware 套用到所有工具 | 部分保留 | 每個工具都要各自包裝 |
| 工具內暫停與恢復 | 無法保留 | 原 runtime 與持久 checkpoint |
| 回傳 `Command` 修改圖狀態 | 無法保留 | 原 runtime。訊息內容可以保留 |
| 讀取圖狀態 | 未驗證 | 推論需要原 runtime，因為 Tool 與模型內沒有圖狀態 |
| 模型失敗時換備援 | 部分保留 | middleware 放進註冊的模型。Hook 只看到主模型 |
| 模型重試 | 部分保留 | 同上，但建議直接用執行環境的重試 |

## 給執行環境的建議

以下是實驗當時的建議。第 2 項已經實作，見[由 Hook 直接回應](usage.md#由-hook-直接回應)，所以上方表格中 `before_tool` 拋出 `agent.ToolError` 時不再結束任務。其餘未實作：

1. **先不新增通用的 wrap Hook**。重試放在 Tool 內就足夠，開放 handler 會讓 Hook 能重複副作用，也會和 Temporal 的重試相乘。
2. **若常需要跳過**，可讓 `before_tool` 回傳結果或拒絕，以同一 call ID 交給模型，不必再加替身工具。
3. **若常需要在失敗後讓模型接手**，可讓 `idempotent` 工具在重試用盡後，選擇回傳錯誤訊息而不是結束任務。

## 重跑

先啟動服務並載入 `dev.env`，見[開發說明](development.md#執行測試)。

```sh
uv sync --locked --extra runtime --extra deepagents
PYTHONPATH=tests uv run --no-sync python -m unittest -v test_wrap_runtime test_experiments_runtime
```

輸出中的 traceback 是刻意製造的失敗，以最後的 `OK` 為準。

[封裝與 Hook](../tests/wrap_app.py) · [測試](../tests/test_wrap_runtime.py) · [模型 middleware 的封裝](../tests/experiment_app.py) · [測試](../tests/test_experiments_runtime.py)
