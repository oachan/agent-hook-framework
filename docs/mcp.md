# MCP 能力：範圍、對照與測試 Server

對應 [issue #17](https://github.com/oachan/agent-hook-framework/issues/17)。`mcp_tools()` 把 MCP Server 的工具變成一份能力，和本機 Tool、技能與 Hook 一起掛到 `agent.profile()`。

測試環境：協議 2026-07-28、[MCP Python SDK](https://pypi.org/project/mcp/) 2.4.1、Streamable HTTP。模型都是固定腳本，不代表真實模型會選對工具。

## 使用

能力作者在 `--app` 模組登記 Server：

```python
from agent_hook_framework.mcp import mcp_server

mcp_server("orders", "https://orders.example/mcp", token_env="ORDERS_MCP_TOKEN")
```

使用者匯入該模組後，以名稱取得工具：

```python
from agent_hook_framework import agent
from agent_hook_framework.capabilities import combine
from agent_hook_framework.mcp import mcp_tools

orders = await mcp_tools("orders", only=["lookup_order"], repeatable=["lookup_order"])
support = agent.profile(**combine(orders, hooks=[MaskField("address")]))
```

- 需要安裝 `mcp` extra。應用端與 Worker 都要能連到 Server，並設定 `token_env` 指定的環境變數。
- `only` 是允許清單，省略時掛上憑證看得到的全部工具。名稱打錯會列出可用名稱。
- `repeatable` 列出重複執行也無害的工具，只有它們失敗時會重試。Server 自己的標示不採用。
- 兩個 Server 有同名工具時，`agent.profile()` 會報錯，可用 `prefix="crm_"` 區分。
- 不同權限請各登記一個名稱，各用自己的 `token_env`。
- 每次請求最多等 60 秒，可用 `mcp_server(..., timeout=...)` 調整，但必須少於 300 秒，因為單一步驟最多 5 分鐘。關閉連線最多另等 5 秒。
- 帶憑證時，非本機的位址必須使用 `https://`。

### 試跑

在專案根目錄啟動[本機服務](../README.md#五分鐘試跑)後，用三個終端機執行。每個都先載入 `dev.env`：`set -a; . ./dev.env; set +a`。

```sh
uv sync --locked --extra runtime --extra mcp
uv run --no-sync python -m agent_hook_framework.examples.order_mcp.server
uv run --no-sync python -m agent_hook_framework.worker --app agent_hook_framework.examples.order_mcp.capabilities
uv run --no-sync python -m agent_hook_framework.examples.order_mcp.run
uv run --no-sync python -m agent_hook_framework.examples.order_mcp.run --local
```

最後兩行分別使用 MCP 工具與本機函式，答案相同，地址都被 Hook 改成 `***`。

## 誰負責什麼

| 時機 | 動作 | 負責者 |
| --- | --- | --- |
| `mcp_tools()` | 連線、協商版本、讀完所有分頁、檢查 schema，然後關閉連線 | 應用端 |
| `agent.profile()` | 固定工具名稱、說明與 schema，隨任務存進 PostgreSQL | 應用端 |
| 模型步驟 | 確認 Server 已登記且憑證存在，不連線 | Worker |
| Tool 步驟 | 依序執行 `before_tool`、檢查參數、連線、必要時重新讀取清單（見下）、`tools/call`、關閉連線、`after_tool` | Worker |
| 每次呼叫 | 檢查權限 | MCP Server |

每次呼叫都用新連線，不跨任務共用。中斷的連線不會接續，可重試的工具由下一次嘗試重新連線。共用連線留給 [#19](https://github.com/oachan/agent-hook-framework/issues/19) 評估。

工具清單有兩種用途，互不影響：

- **給模型看的清單**：在 `mcp_tools()` 讀取，建立 Profile 時固定，不接收清單變更通知。要更新，請重新呼叫 `mcp_tools()` 並建立新的 Profile。
- **執行前的檢查**：未列入 `repeatable` 的工具，以及 schema 含 `x-mcp-header` 的工具，每次呼叫前會讀完 Server 目前的清單。工具不在清單上就不送出。這次讀取不會更新 Profile。

Server 變動後：

| Server 的變動 | 已建立的 Profile | 新的 Profile |
| --- | --- | --- |
| 新增工具、改寫說明 | 看不到 | 看得到 |
| 移除工具 | 仍列出。呼叫結果依移除的時點而定，見[結果與錯誤](#結果與錯誤) | 看不到 |

## 本機 Tool 與 MCP 對照

以同名、同說明的 `lookup_order` 執行同一段腳本，並掛上改參數、遮蔽與記錄用的 Hook：

| 比較 | 結果 |
| --- | --- |
| Hook 順序、參數轉換、call ID、輪數、對話內容 | 相同 |
| 查無訂單 | 相同，模型收到錯誤後任務繼續 |
| Hook 拒絕或直接回應 | Server 執行 0 次 |
| 參數不符 | 都不執行。錯誤文字不同，且 MCP 只有在 schema 禁止時才拒絕多餘參數 |
| 每次呼叫 | MCP 多一次連線 |

## 結果與錯誤

| Server 回傳 | 模型與 Hook 收到 |
| --- | --- |
| 文字 | 文字 |
| 結構化資料 | 原本的資料。同時附上的文字會略過 |
| 檔案連結、內嵌文字檔 | `{"result": ..., "files": [...]}`，不會自動下載 |
| 圖片、聲音、二進位檔 | 錯誤，並說明工具已執行但格式不支援 |

| 失敗情況 | 可重試的工具 | 其他工具 |
| --- | --- | --- |
| `isError` | 模型收到訊息，任務繼續 | 相同 |
| Server 拒絕憑證（HTTP 401） | 模型收到拒絕，任務繼續 | 相同 |
| 執行前的清單沒有這個工具（已移除，或憑證看不到） | 只有含 `x-mcp-header` 的工具會檢查，結果相同 | 不送出。模型收到「沒有執行」，任務繼續 |
| `tools/call` 回傳 -32602（參數無效）或 -32601（方法不存在） | 模型收到拒絕，任務繼續 | 1 次，`RunOutcomeUnknown`，任務停止，需要查證 |
| 連不上 Server，或執行前讀取清單失敗 | 最多嘗試 3 次，然後 `ToolFailed` | 1 次，`ToolFailed`，並說明沒有執行 |
| 其他協議錯誤、回覆中斷、逾時 | 最多嘗試 3 次，然後 `ToolFailed` | 1 次，`RunOutcomeUnknown` |

送出之後，-32602 或 -32601 都不能證明工具沒有執行。例如 Python SDK 的 Server 在工具寫入後發生資料驗證錯誤時，也會回傳 -32602。所以工具被移除或憑證看不到時，結果依時點而定：

- **執行前的清單已經沒有它**：確定沒有送出，任務可以繼續。
- **清單上還有，送出後才收到這兩個錯誤碼**：未列入 `repeatable` 的工具一律回報結果未知。即使實際上沒有寫入，或工具後來從清單消失，也不會改判。

### 寫入次數

`cancel_order` 沒有標示可重試，在真實 Temporal 流程中計數：

| 情況 | 到達工具的呼叫 | 實際寫入 | 任務結果 |
| --- | --- | --- | --- |
| 寫入後回覆中斷 | 1 | 1 | `RunOutcomeUnknown` |
| 寫入後不回覆，直到逾時 | 1 | 1 | `RunOutcomeUnknown` |
| 寫入後 Server 回傳協議錯誤或整個停止（只測單次呼叫） | 1 | 1 | 結果未知 |
| 寫入後工具從清單移除，並回傳 -32602 或 -32601 | 1 | 1 | `RunOutcomeUnknown` |
| 執行前的清單還有工具，送出時才移除（只測單次呼叫） | 0 | 0 | 結果未知 |
| 寫入前逾時 | 1 | 0 | `RunOutcomeUnknown` |
| 寫入後取消任務 | 1 | 1 | 取消 |

系統不會重送，但也不知道寫入是否成功，需要人工查證。取消任務後，Worker 要到下一次回報才會得知，實測約 16 秒，這段時間內 Server 仍可能完成寫入。

## 權限與憑證

- 兩種權限並行執行時，各自只看到自己的工具。即使偽造 Profile 去要求未授權的工具，也不會寫入或洩漏資料：清單上沒有就不送出，略過清單直接呼叫時 Server 也會拒絕。
- 憑證只從環境變數讀取。測試確認它沒有出現在 Profile、模型請求、PostgreSQL、Temporal 歷史或錯誤訊息。
- Server 的完整位址會出現在 Worker 日誌，所以不要把金鑰寫在網址裡。網址含帳號密碼時會直接報錯。
- 如果 Server 把憑證寫進工具結果，系統不會偵測。
- 工具說明與結果都來自 Server，會直接交給模型。只登記信任的 Server。

## Resources 與 Prompts

這兩項沒有做成正式能力。以下只用同一個 SDK 的 Client 實測最基本的列出與讀取：

| 項目 | 實測 | 能否包成能力 |
| --- | --- | --- |
| Resources | 列出一份文字資源，讀取後包成 `Skill`，再由 `read_skill` 按需讀取 | 固定的文字可以，內容在建立 Profile 時固定。隨時更新的內容需要另寫 Tool |
| Prompts | 列出一個範本，帶入參數後當成任務文字 | 可以在應用端取用，通常由使用者選擇，不適合讓模型呼叫 |

未驗證：分頁、資源範本、訂閱更新、二進位資源、多則訊息的 Prompt，以及依權限顯示。

## 測試 Server

[`examples/order_mcp/server.py`](../src/agent_hook_framework/examples/order_mcp/server.py) 可供 [#18](https://github.com/oachan/agent-hook-framework/issues/18) 與 [#19](https://github.com/oachan/agent-hook-framework/issues/19) 重用，只使用合成資料。

- **在測試中**：`async with running(OrderServer(tokens)) as url`，直接讀寫 `calls`、`writes`、`faults`、`open_connections` 等屬性。範例見 [`test_mcp.py`](../tests/test_mcp.py) 的 `McpTestCase`。
- **獨立執行**：照上面的試跑啟動，用 `GET /stats` 讀取計數，用 `POST /faults` 指定接下來的呼叫如何失敗。這兩個路徑沒有權限檢查，只能放在本機。

```sh
curl -s http://127.0.0.1:8765/stats
curl -s http://127.0.0.1:8765/faults -H 'content-type: application/json' -d '["drop", "slow"]'
```

| 故障 | 行為 |
| --- | --- |
| `error` | 執行前回傳協議錯誤 |
| `slow` | 等 2 秒才執行 |
| `drop` | 執行後，在回覆途中中斷連線 |
| `hang` | 執行後不回覆 |

工具有 `lookup_order`、`get_receipt`（可指定回傳格式）與需要寫入權限的 `cancel_order`。

## 缺口與未驗證

- **傳輸**：未測 stdio 與 SSE。較舊的協議版本（2025-11-25）只測單次呼叫：查詢、憑證被拒、連不上、寫入後 Server 停止，以及關閉時沒有回應。
- **授權**：只支援固定的 bearer token。未測需要登入的 OAuth 流程與憑證自動更新。
- **第三方 Server**：未測。
- **反問使用者**：不支援。Server 要求補充資料時視為失敗，不會重送。
- **輸出 schema**：不檢查 Server 的結果是否符合它宣告的格式。
- **查證寫入結果**：需要去重機制，屬於後續階段。

## 重跑

```sh
uv sync --locked --extra runtime --extra deepagents --extra temporal --extra mcp
PYTHONPATH=tests uv run --no-sync python -m unittest -v test_mcp
# 完整流程：先啟動服務並載入 dev.env
PYTHONPATH=tests uv run --no-sync python -m unittest -v test_mcp_runtime
```
