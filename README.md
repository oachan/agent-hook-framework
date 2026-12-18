# Agent Hook Framework

Python 實作工作區。目標是在既有 Temporal Model／Tool Activity 內加入可由 Worker 註冊的 Hook，並用一個具名 adapter 驗證 Deep Agents middleware 的轉換相容性。

- [Deep Agents Middleware Survey｜Hook 轉換相容性分析](https://app.notion.com/p/4393fec3cd3781cda9bee9a68d2f3556)
- [Agent Hook Framework｜Temporal MVP 架構設計與跨框架擴充](https://app.notion.com/p/4393fec3cd3781e388ecdd48004dda2a)
- [既有 Deep Agents + Temporal 實驗室](../deepagents-temporal-lab/README.md) 採 `temporalio-deepagents` 整合，可作為本機 Temporal 與 Worker 的參考。正式串接仍需對照平台的 Activity 契約。

## 第一個可獨立驗證的案例

第一階段在本機驗證 `UnsupportedContentMiddleware` 經 `before_model` 轉換後，與原生 middleware 傳到模型的 request 一致。測試使用記錄 request 的 stub model，可離線執行，無需 Temporal 伺服器或模型 API key。

```sh
uv sync --locked --extra deepagents
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```

本機驗證版本為 CPython 3.12.16、Deep Agents 0.7.53、LangChain 1.7.0、LangChain Core 1.9.5，解析結果見 `uv.lock`。Adapter 測試涵蓋文字替代、圖片原樣保留、缺少 profile 時的原生預設、工具訊息能力、原始歷史隔離、最終模型變更、單次轉換與不支援的註冊。Context 與 Dispatcher 使用標準函式庫，Core 測試也可在停用 site-packages 的 Python 執行。

### 組合方式

以 Worker 的實際模型物件建立模型名稱到實例的對應，用 `from_middleware(UnsupportedContentMiddleware(), models=models)` 註冊具名 adapter。把它放在會改變模型或訊息的 Hook 之後，讓轉換使用最終選定模型的 profile。每次以選定模型的識別、profile 與結構化訊息建立 `ModelRequestContext`，呼叫 `await dispatcher.before_model(context)`，將回傳的模型與訊息送入既有模型呼叫。Deep Agents 整合時可用 LangChain 的 `messages_to_dict`／`messages_from_dict` 映射訊息，包含內容區塊與工具呼叫識別。

adapter 使用 0.7.53 版內部的 `_filter_request` 重用原生轉換。版本與類別在註冊時檢查，升版前須重跑原生對照；Core 介面維持框架獨立。 [LangChain API reference](https://reference.langchain.com/python/deepagents/middleware/unsupported_content/UnsupportedContentMiddleware)

## Middleware 相容性

| 具名 adapter | Hook 點 | 本機對照範圍 |
| --- | --- | --- |
| `UnsupportedContentMiddleware` | `before_model` | 依最終模型能力轉換多模態 request，保留原始歷史。 |
| `AnthropicPromptCachingMiddleware` 與 Deep Agents 預設的 lazy Anthropic wrapper | `before_model` | 支援閾值、TTL、非 Anthropic 模型策略、system content 快取標記及 `model_settings.cache_control`。`langchain-anthropic` 固定為 1.9.1。Core 傳遞序列化工具 schema，原生 `BaseTool.extras` 標記留待工具物件整合。 |
| Deep Agents `_ToolExclusionMiddleware` | `before_model`、`before_tool` | 過濾平面與 OpenAI function 格式的工具 schema。呼叫被排除工具時拋出 `ToolExcludedError`，呼叫端可用 `to_tool_message()` 回傳等價的錯誤 `ToolMessage`。一個 adapter 使用一份固定排除清單。 |

以 `from_middleware(middleware, models=models)` 把 adapter 加入同一份 Hook 清單。在工具注入後做排除，在模型選定及 system prompt 組合後做 caching。`before_tool` 應位於工具執行之前；遇到 `ToolExcludedError` 時，呼叫端可直接以錯誤訊息回覆該次 tool call。工具排除是模型宣告與執行行為的一致性檢查，工具權限仍由執行端控制。 [Anthropic Prompt Caching API](https://reference.langchain.com/python/langchain-anthropic/middleware/prompt_caching/AnthropicPromptCachingMiddleware)

Middleware 對照只使用本機 request 與假模型，可獨立執行。

```sh
uv sync --locked --extra deepagents
PYTHONPATH=src:tests .venv/bin/python -m unittest -v test_deepagents_adapter test_middleware_compatibility test_history_repair
```

### 恢復時修補工具歷史

在 resume 邊界呼叫 `repair_tool_call_history(middleware, history, statuses=...)`。傳入 `PatchToolCallsMiddleware`、完整的序列化歷史與同一時間點的工具狀態，以 `tool_call_id` 對應 `ToolCallStatus`。Adapter 重用原生錯誤訊息，回傳新的歷史快照與待處理的呼叫 ID。 [原生 Middleware API](https://reference.langchain.com/python/deepagents/middleware/patch_tool_calls/PatchToolCallsMiddleware)

- 已有工具結果時保留原樣。已確認取消或中斷的呼叫，以及無執行狀態但已有 ID 的格式錯誤呼叫，會補上同 ID 的錯誤 `ToolMessage`。
- 等待、執行中、狀態未知、已完成但結果尚未寫入的呼叫會保留為待處理。缺少 ID 的呼叫也會讓 `ready_for_model` 為 `False`，由呼叫端先處理再送模型。
- 以同一快照重算會得到相同的修補訊息 ID。以修補後的歷史再次恢復時，已有結果的工具不會再補。此函式只產生快照，若要持久化，呼叫端需用相同歷史與工具狀態版本做條件寫入，遇到競爭更新時重新取得快照。 [恢復 adapter](src/agent_hook_framework/history_repair.py) · [本機測試](tests/test_history_repair.py)

## Hook 用法

`HookDispatcher` 接受同一份模型和工具 Hook 清單，依各 Hook 點的註冊順序執行。Transform 回傳同型別 Context，Event 回傳 `None` 並取得獨立的資料副本。呼叫識別由呼叫端提供，會保留至分派結束。

模型回傳後，以回應、tool calls、usage、provider metadata 和可取得的 refusal／error 資訊組成 `ModelResponseContext`，呼叫 `await dispatcher.after_model(context)`，再使用回傳的 Context 產生既有 Activity 輸出。

工具呼叫端先建立 `ToolRequestContext` 並呼叫 `await dispatcher.before_tool(context)`，以回傳的參數執行工具。工具完成後，用結果、結果 metadata 和原本的呼叫識別建立 `ToolResponseContext`，再呼叫 `await dispatcher.after_tool(context)`。兩個工具 Context 都需要 `tool_call_id` 與邏輯呼叫的 `invocation_id`。 [模型與工具呼叫測試](tests/test_core.py)

## 本機 Temporal 模擬

```sh
uv sync --locked --extra deepagents --extra temporal
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```

測試會啟動本機 Temporal 開發伺服器，首次執行時由 SDK 下載開發伺服器。已用 Temporal Python SDK 1.38.0、CLI 1.10.2／Server 1.32.3 與 Deep Agents 0.7.53 驗證。模型使用 stub，無需模型 API key。 [Temporal Python 測試文件](https://docs.temporal.io/develop/python/best-practices/testing-suite)

- [實驗 Workflow](src/agent_hook_framework/example_workflow.py) 排程 `agent.model` 與 `agent.tool`，Activity 的單次嘗試上限為 10 秒，最多嘗試 2 次，首次重試間隔為 100 毫秒。零 Hook 案例核對模型實際輸入、輸出與 Workflow History。
- [Activity 整合層](src/agent_hook_framework/temporal_runtime.py) 在 Activity 內呼叫四個 Hook。邏輯 ID 由 Workflow namespace、Workflow ID、Run ID、Activity ID 組成，Activity 重試沿用同一組值。
- [工具與 Worker 範例](src/agent_hook_framework/example_worker.py) 將工具寫入與去重紀錄放在同一個 SQLite transaction。首次 `after_tool` 失敗後，Temporal 重試會取回已提交結果。正式外部工具需使用其實際的持久去重能力。
- [Hook 範例](src/agent_hook_framework/example_hooks.py) 示範 RAG 注入、不重試的規則拒絕、以及告警後保留成功結果的觀測策略。[整合測試](tests/test_temporal_integration.py) 將三者和 Deep Agents adapter 放進同一份 Worker 設定，另外對照切換模型前後的原生 request。

## 後續邊界

- `MemoryMiddleware` 可先驗證 prompt 注入。記憶載入與 session 隔離涉及 backend 和 agent 生命週期。
- Filesystem、Skills、Summarization、Subagents、HITL 等完整能力涉及工具註冊、狀態、backend 或其他 runtime 契約，按需求決定哪些部分要獨立實作。

`src/agent_hook_framework/` 放實作，`tests/` 放測試。正式 Temporal MVP 仍須以平台 Activity schema、Worker 註冊入口與公司使用的 Deep Agents 版本驗證，進度見 [plan.md](plan.md)。
