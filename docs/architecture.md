# 架構

## 目標

把 Agent 周邊的功能（提示調整、技能、驗證、追蹤等）封裝成可重用、可組合的能力。能力作者寫一次，使用者在 `agent.profile()` 選用並設定，不必修改 Agent 迴圈、Workflow 或 Worker。

本專案自建可執行的 MVP 來驗證這個做法，沒有外部平台接入的工作。需求與驗收見 [issue #4](https://github.com/oachan/agent-hook-framework/issues/4)（MVP）與 [issue #2](https://github.com/oachan/agent-hook-framework/issues/2)（能力封裝）。

## 組成

| 層 | 責任 | 位置 |
| --- | --- | --- |
| Hook Core | 四個掛點、Context 與 Dispatcher，只用標準函式庫 | [`core/`](../src/agent_hook_framework/core) |
| Profile 與執行環境 | 檢查定義、Agent 迴圈、儲存與 Worker | [`agent.py`](../src/agent_hook_framework/agent.py)、[`runtime/`](../src/agent_hook_framework/runtime)、[`worker.py`](../src/agent_hook_framework/worker.py) |
| 能力 | 把 Hook 與 Tool 組成一份，並提供技能、結果過濾、對話壓縮、待辦清單與 MCP 工具 | [`capabilities.py`](../src/agent_hook_framework/capabilities.py)、[`skills.py`](../src/agent_hook_framework/skills.py)、[`conversation.py`](../src/agent_hook_framework/conversation.py)、[`mcp.py`](../src/agent_hook_framework/mcp.py) |
| 可攜能力 | 不依賴任何平台的 Hook 邏輯，各平台另寫接合層，見[說明](portable-hooks.md) | [`portable_hooks`](../packages/portable_hooks) |
| Deep Agents 整合 | middleware adapter 與本機 runtime | [`middleware/`](../src/agent_hook_framework/middleware)、[`integrations/`](../src/agent_hook_framework/integrations) |

`agent.profile()` 與 Deep Agents 整合共用同一份 Hook Core，但註冊 Hook 的方式不同，見 [Deep Agents 整合](middleware.md#與-agentprofile-的關係)。

## 執行流程

1. `profile()` 檢查並固定定義。Hook 與 Tool 只留下名稱、版本與設定，不傳送程式碼。外部工具（目前是 [MCP](mcp.md)）另外留下說明與參數 schema，因為 Worker 沒有對應的 Python 函式。
2. `run()` 先把定義與輸入寫入 PostgreSQL，再啟動 Temporal Workflow。Temporal 只收到任務 ID、輪次、呼叫序號與可否重試。
3. 每輪由 Worker 依設定重建 Hook 與 Tool，再執行一次模型步驟，以及零到多次 Tool 步驟。每個步驟的結果各自寫入 PostgreSQL。
4. 模型不再要求 Tool 時，`run()` 從 PostgreSQL 讀回答案。

Worker 中斷時，已記錄的 Tool 不會重跑，未完成的模型步驟約 20 秒後由其他 Worker 接手。

## Hook 契約

### 四個掛點

| 掛點 | 可取得的資料 |
| --- | --- |
| `before_model` | 結構化訊息、system message、tool schema、模型參數、模型識別與能力 |
| `after_model` | 模型回應、tool calls、usage、provider metadata，以及可取得時的拒絕與錯誤資訊 |
| `before_tool` | Tool 名稱、參數、`tool_call_id`、`invocation_id` |
| `after_tool` | Tool 結果、結果 metadata、呼叫參數（唯讀，Hook 改寫後、型別轉換前）、`tool_call_id`、`invocation_id` |

欄位定義見 [`contexts.py`](../src/agent_hook_framework/core/contexts.py)。

### 識別欄位

四個掛點都有以下欄位，`agent.profile()` 會全部填入，Hook 只能讀取：

| 欄位 | 代表 | 長任務接續後 |
| --- | --- | --- |
| `run_id` | 一次 `run()`。Tool 也能取得，用來區分資料 | 不變 |
| `execution_id` | 一段 Temporal 執行，供追查 Temporal 紀錄 | 改變 |
| `invocation_id` | 一次模型或 Tool 步驟，重試時不變 | 每個步驟各自不同 |
| `agent_id` | profile 的名稱，不保證唯一 | 不變 |

`before_model` 另有 `session_id`，供沿用 Deep Agents 的 Hook 使用。在 `agent.profile()` 中它與 `run_id` 相同。

### 規則

| ID | 規則 |
| --- | --- |
| CORE-1 | Core 可在沒有安裝 Temporal、Deep Agents 或 LangGraph 的環境使用與測試。 |
| CORE-2 | Hook 依清單順序執行，只需實作用到的掛點。回傳同型別 Context 會改變後續資料，回傳 `None` 只觀察。 |
| CORE-3 | `before_tool` 可以用 `context.respond()` 或 `ToolError` 直接回應。Tool 與後面的 `before_tool` 不執行，`after_tool` 全部執行。 |
| CORE-4 | 標示 `stage` 的 Hook 必須依改寫、檢查、直接回應的順序排列，否則在建立 Agent 時拒絕。見[標示 Hook 的角色](capability-packaging.md#標示-hook-的角色)。 |
| CTX-1 | 每次呼叫有自己的 Context。`before_model` 只改變當次請求，不改變保存的對話。 |
| INT-1 | Hook 在原本的模型或 Tool 步驟內執行，不增加 Temporal 步驟，也不控制重試與逾時。 |
| INT-2 | 重試時沿用同一個 `invocation_id`，有副作用的 Tool 可用它去重。 |
| INT-3 | 同一次 `run()` 的 Hook 與 Tool 收到相同的 `run_id`。模型看不到，Hook 不能修改。 |
| ADP-1 | 具名 adapter 在最終模型選定後轉換請求，結果與原生 middleware 相同。 |
| ADP-2 | 轉換只影響當次請求。不支援的 middleware 類別或版本在註冊時失敗。 |

`agent.profile()` 目前只把 `run_id` 交給 Tool，沒有 `invocation_id`，因此還不能在 Tool 內去重。它改為只執行一次有副作用的 Tool，無法確認結果時回報 `RunOutcomeUnknown`。第一階段的[實驗 Worker](../src/agent_hook_framework/examples/worker.py) 則示範以同一個 ID 去重。

## 目前不做

Agent 起訖掛點、包住整個呼叫的 handler、由 Hook 重試，或用 `before_model` 跳過模型。需要跨任務狀態或暫停與恢復的功能，例如人工審批，無法只靠這四個掛點完成。

## 延伸閱讀

- [六項能力的移植盤點](portability-inventory.md)：哪些 Deep Agents 功能可以只靠 Hook 移植，哪些還需要工具或服務。
- [第一階段完成紀錄](plan.md)：`agent.profile()` 之前的實驗 Worker 與 middleware adapter，當時以本機 Worker 模擬平台。
