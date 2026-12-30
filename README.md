# Agent Hook Framework

## 專案結構

| 路徑 | 內容 |
| --- | --- |
| [`main.py`](main.py) | 在專案根目錄執行的本機示範入口。 |
| [`core/`](src/agent_hook_framework/core) | 四個 Hook 點、Context 與 Dispatcher。 |
| [`middleware/`](src/agent_hook_framework/middleware) | 依功能拆分的 adapter，從 `agent_hook_framework.middleware` 匯入。 |
| [`examples/`](src/agent_hook_framework/examples) | 本機示範和 Temporal 範例的 Workflow、Worker 與應用 Hook。 |
| [`integrations/`](src/agent_hook_framework/integrations) | 可重用的 Deep Agents 與 Temporal 整合入口。 |
| [`docs/`](docs) | [實作意圖](docs/intent.md)、[規格](docs/spec.md)與[實作計畫](docs/plan.md)。 |
| [`tests/`](tests) | Core、各 middleware 的行為對照，以及本機整合測試。 |

Python 實作工作區。目標是在既有 Temporal Model／Tool Activity 內加入可由 Worker 註冊的 Hook，並用一個具名 adapter 驗證 Deep Agents middleware 的轉換相容性。

- [Deep Agents Middleware Survey｜Hook 轉換相容性分析](https://app.notion.com/p/4393fec3cd3781cda9bee9a68d2f3556)
- [Agent Hook Framework｜Temporal MVP 架構設計與跨框架擴充](https://app.notion.com/p/4393fec3cd3781e388ecdd48004dda2a)
- [既有 Deep Agents + Temporal 實驗室](../deepagents-temporal-lab/README.md) 採 `temporalio-deepagents` 整合，可作為本機 Temporal 與 Worker 的參考。正式串接仍需對照平台的 Activity 契約。

## 先跑一次

在專案根目錄執行。`main.py` 會以本機回聲模型跑一次 Deep Agents 呼叫，印出由 `after_model` 加上標記的回應。

```sh
uv sync --locked --extra deepagents
PYTHONPATH=src .venv/bin/python main.py --prompt '驗證 Hook 入口'
```

要在其他 Python 程式使用，可從 `agent_hook_framework` 匯入 Core。`create_local_agent` 和 `ActivityHooks` 的匯入路徑分別是 `agent_hook_framework.integrations.deepagents` 和 `agent_hook_framework.integrations.temporal`。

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
| `AnthropicPromptCachingMiddleware` 與 Deep Agents 預設的 lazy Anthropic wrapper | `before_model` | 支援閾值、TTL、非 Anthropic 模型策略、system content 快取標記及 `model_settings.cache_control`。透過 `registered_tools` 對照原生 `BaseTool` 的工具快取標記。`langchain-anthropic` 固定為 1.9.1。 |
| Deep Agents `_ToolExclusionMiddleware` | `before_model`、`before_tool` | 過濾平面與 OpenAI function 格式的工具 schema。支援固定排除清單與 `from_tool_exclusion_profiles(...)` 依最終模型過濾。呼叫被排除工具時可將 `ToolExcludedError` 轉成等價的錯誤 `ToolMessage`。 |
| `ModelRefusalMiddleware` | `after_model` | 辨識原生 refusal block 並保留拒絕原因。Activity 可指定後備模型，最後仍遭拒絕時回傳不可重試的 `ModelRefusal`。 |

以 `from_middleware(middleware, models=models)` 把 adapter 加入同一份 Hook 清單。在工具注入後做排除，在模型選定及 system prompt 組合後做 caching。`before_tool` 應位於工具執行之前；遇到 `ToolExcludedError` 時，呼叫端可直接以錯誤訊息回覆該次 tool call。工具排除是模型宣告與執行行為的一致性檢查，工具權限仍由執行端控制。 [Anthropic Prompt Caching API](https://reference.langchain.com/python/langchain-anthropic/middleware/prompt_caching/AnthropicPromptCachingMiddleware)

Middleware 對照只使用本機 request 與假模型，可獨立執行。

```sh
uv sync --locked --extra deepagents
PYTHONPATH=src:tests .venv/bin/python -m unittest -v test_deepagents_adapter test_middleware_compatibility test_history_repair test_session_memory
```

### 恢復時修補工具歷史

在 resume 邊界呼叫 `repair_tool_call_history(middleware, history, statuses=...)`。傳入 `PatchToolCallsMiddleware`、完整的序列化歷史與同一時間點的工具狀態，以 `tool_call_id` 對應 `ToolCallStatus`。Adapter 重用原生錯誤訊息，回傳新的歷史快照與待處理的呼叫 ID。 [原生 Middleware API](https://reference.langchain.com/python/deepagents/middleware/patch_tool_calls/PatchToolCallsMiddleware)

- 已有工具結果時保留原樣。已確認取消或中斷的呼叫，以及無執行狀態但已有 ID 的格式錯誤呼叫，會補上同 ID 的錯誤 `ToolMessage`。
- 等待、執行中、狀態未知、已完成但結果尚未寫入的呼叫會保留為待處理。缺少 ID 的呼叫也會讓 `ready_for_model` 為 `False`，由呼叫端先處理再送模型。
- 以同一快照重算會得到相同的修補訊息 ID。以修補後的歷史再次恢復時，已有結果的工具不會再補。此函式只產生快照，若要持久化，呼叫端需用相同歷史與工具狀態版本做條件寫入，遇到競爭更新時重新取得快照。 [恢復 adapter](src/agent_hook_framework/middleware/history_repair.py) · [本機測試](tests/test_history_repair.py)

### 載入並注入 Session Memory

在 session 啟動時，用已限定該 session 存取範圍的 backend 建立 `MemoryMiddleware`，再呼叫 `load_session_memory(middleware, session_id=..., models=...)`。載入會依 `sources` 的順序讀取檔案，並重用原生的 prompt 格式。將回傳的 Hook 加入該 session 的 Dispatcher，每次建立 `ModelRequestContext` 時填入相同的 `session_id`。實驗 Activity 也可透過 `ModelCall.session_id` 傳遞。 [原生 MemoryMiddleware API](https://reference.langchain.com/python/deepagents/middleware/memory/MemoryMiddleware)

同一 session 共用已載入的快照，每輪只投影到當次 system prompt。當次請求重複分派時會保留單份記憶。其他 session 的請求會被拒絕。要讀到檔案更新時，重新呼叫載入函式取得新快照。使用 Anthropic prompt caching 時，先加入靜態快取標記再加 Memory Hook，讓動態記憶有自己的快取標記。 [實作](src/agent_hook_framework/middleware/session_memory.py) · [本機驗收](tests/test_session_memory.py)

## Hook 用法

`HookDispatcher` 接受同一份模型和工具 Hook 清單，依各 Hook 點的註冊順序執行。Transform 回傳同型別 Context，Event 回傳 `None` 並取得獨立的資料副本。呼叫識別由呼叫端提供，會保留至分派結束。

模型回傳後，以回應、tool calls、usage、provider metadata 和可取得的 refusal／error 資訊組成 `ModelResponseContext`，呼叫 `await dispatcher.after_model(context)`，再使用回傳的 Context 產生既有 Activity 輸出。

工具呼叫端先建立 `ToolRequestContext` 並呼叫 `await dispatcher.before_tool(context)`，以回傳的參數執行工具。工具完成後，用結果、結果 metadata 和原本的呼叫識別建立 `ToolResponseContext`，再呼叫 `await dispatcher.after_tool(context)`。兩個工具 Context 都需要 `tool_call_id` 與邏輯呼叫的 `invocation_id`。 [模型與工具呼叫測試](tests/test_core.py)

### 技能目錄與按需載入

`Skills` 由同一份技能產生目錄 Hook 與讀取 Tool，模型先看名稱與簡述，需要時才讀全文，且只能讀允許的技能。 [用法與實驗結果](docs/skills-experiment.md)

## 本機 Temporal 模擬

```sh
uv sync --locked --extra deepagents --extra temporal
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```

測試會啟動本機 Temporal 開發伺服器，首次執行時由 SDK 下載開發伺服器。已用 Temporal Python SDK 1.38.0、CLI 1.10.2／Server 1.32.3 與 Deep Agents 0.7.53 驗證。模型使用 stub，無需模型 API key。 [Temporal Python 測試文件](https://docs.temporal.io/develop/python/best-practices/testing-suite)

- [實驗 Workflow](src/agent_hook_framework/examples/workflow.py) 排程 `agent.model` 與 `agent.tool`，Activity 的單次嘗試上限為 10 秒，最多嘗試 2 次，首次重試間隔為 100 毫秒。零 Hook 案例核對模型實際輸入、輸出與 Workflow History。
- [Activity 整合層](src/agent_hook_framework/integrations/temporal.py) 在 Activity 內呼叫四個 Hook。邏輯 ID 由 Workflow namespace、Workflow ID、Run ID、Activity ID 組成，Activity 重試沿用同一組值。
- [工具與 Worker 範例](src/agent_hook_framework/examples/worker.py) 將工具寫入與去重紀錄放在同一個 SQLite transaction。首次 `after_tool` 失敗後，Temporal 重試會取回已提交結果。正式外部工具需使用其實際的持久去重能力。
- [Hook 範例](src/agent_hook_framework/examples/hooks.py) 示範 RAG 注入、不重試的規則拒絕、以及告警後保留成功結果的觀測策略。[整合測試](tests/test_temporal_integration.py) 將三者和 Deep Agents adapter 放進同一份 Worker 設定，另外對照切換模型前後的原生 request。

## 本機 Deep Agents Runtime

`create_local_agent(model, dispatcher=..., **options)` 將四個 Hook 接到 Deep Agents 的 async model/tool 呼叫，保持原生工具、子代理、摘要狀態及 `Command` 更新。以 `await agent.ainvoke(...)` 執行，並在 config 傳入穩定的 `thread_id`。傳入 `backend`、`permissions`、`skills`、`subagents` 或 `interrupt_on` 啟用對應能力，`todo=True` 加入 `TodoListMiddleware`。可傳入 `checkpointer`，預設是本機記憶體 checkpoint。 [本機入口](src/agent_hook_framework/integrations/deepagents.py)

審批中的工具參數應在 `after_model` 設定，讓 review 可看到實際要執行的內容。若 `before_tool` 試圖改寫已進入審批流程的參數，執行會回報工具錯誤。一般工具仍可在 `before_tool` 轉換參數。模型切換時，執行層從發出工具呼叫的模型取得同一份排除規則。 [本機驗收](tests/test_local_agent.py) · [原生審批說明](https://docs.langchain.com/oss/python/deepagents/human-in-the-loop)

```sh
PYTHONPATH=src:tests .venv/bin/python -m unittest -v test_local_agent test_middleware_compatibility
```

正式環境的記憶與檔案授權、持久化、checkpoint 及活動重試仍依應用端契約接入。 [12 項驗收清單](docs/plan.md#6-常用-deep-agents-middleware-驗收清單)

`src/agent_hook_framework/` 放實作，`tests/` 放測試。正式 Temporal MVP 仍須以平台 Activity schema、Worker 註冊入口與公司使用的 Deep Agents 版本驗證，進度見 [plan.md](docs/plan.md)。
