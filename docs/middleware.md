# Deep Agents 整合

說明如何把既有的 Deep Agents middleware 轉成 Hook，以及如何在本機的 Deep Agents 使用同一套 Hook。內容以 Deep Agents 0.7.53 為準。

## 與 agent.profile() 的關係

本頁的 Hook 由呼叫端放進 `HookDispatcher`，**不能掛到 `agent.profile()`**。`from_middleware(...)` 的結果沒有註冊成可在 Worker 重建的 Hook，部分還持有模型物件，直接掛載會得到 `ProfileError`。

| 想做的事 | 做法 |
| --- | --- |
| 建立可執行的 Agent 並掛自己的 Hook | [`agent.profile()`](usage.md) |
| 在本機的 Deep Agents 使用 Hook | [`create_local_agent()`](#本機-deep-agents-runtime) |
| 在自己的模型或 Tool 呼叫前後執行 Hook | [`HookDispatcher`](#直接使用-dispatcher) |

## 支援的 middleware

| 具名 adapter | Hook 點 | 本機對照範圍 |
| --- | --- | --- |
| `UnsupportedContentMiddleware` | `before_model` | 依最終模型能力轉換多模態 request，保留原始歷史。 |
| `AnthropicPromptCachingMiddleware` 與 Deep Agents 預設的 lazy Anthropic wrapper | `before_model` | 支援閾值、TTL、非 Anthropic 模型策略、system content 快取標記及 `model_settings.cache_control`。透過 `registered_tools` 對照原生 `BaseTool` 的工具快取標記。`langchain-anthropic` 固定為 1.9.1。 |
| Deep Agents `_ToolExclusionMiddleware` | `before_model`、`before_tool` | 過濾平面與 OpenAI function 格式的工具 schema。支援固定排除清單與 `from_tool_exclusion_profiles(...)` 依最終模型過濾。呼叫被排除工具時可將 `ToolExcludedError` 轉成等價的錯誤 `ToolMessage`。 |
| `ModelRefusalMiddleware` | `after_model` | 辨識原生 refusal block 並保留拒絕原因。Activity 可指定後備模型，最後仍遭拒絕時回傳不可重試的 `ModelRefusal`。 |

以 `from_middleware(middleware, models=models)` 把 adapter 加入同一份 Hook 清單。在工具注入後做排除，在模型選定及 system prompt 組合後做 caching。`before_tool` 應位於工具執行之前；遇到 `ToolExcludedError` 時，呼叫端可直接以錯誤訊息回覆該次 tool call。工具排除是模型宣告與執行行為的一致性檢查，工具權限仍由執行端控制。 [Anthropic Prompt Caching API](https://reference.langchain.com/python/langchain-anthropic/middleware/prompt_caching/AnthropicPromptCachingMiddleware)

以下兩項使用各自的函式，不經過 `from_middleware`：[`PatchToolCallsMiddleware`](#恢復時修補工具歷史) 與 [`MemoryMiddleware`](#載入並注入-session-memory)。

## 使用具名 adapter

以 Worker 的實際模型物件建立模型名稱到實例的對應，用 `from_middleware(UnsupportedContentMiddleware(), models=models)` 註冊具名 adapter。把它放在會改變模型或訊息的 Hook 之後，讓轉換使用最終選定模型的 profile。每次以選定模型的識別、profile 與結構化訊息建立 `ModelRequestContext`，呼叫 `await dispatcher.before_model(context)`，將回傳的模型與訊息送入既有模型呼叫。Deep Agents 整合時可用 LangChain 的 `messages_to_dict`／`messages_from_dict` 映射訊息，包含內容區塊與工具呼叫識別。

adapter 使用 0.7.53 版內部的 `_filter_request` 重用原生轉換。版本與類別在註冊時檢查，升版前須重跑原生對照；Core 介面維持框架獨立。 [LangChain API reference](https://reference.langchain.com/python/deepagents/middleware/unsupported_content/UnsupportedContentMiddleware)

## 恢復時修補工具歷史

在 resume 邊界呼叫 `repair_tool_call_history(middleware, history, statuses=...)`。傳入 `PatchToolCallsMiddleware`、完整的序列化歷史與同一時間點的工具狀態，以 `tool_call_id` 對應 `ToolCallStatus`。Adapter 重用原生錯誤訊息，回傳新的歷史快照與待處理的呼叫 ID。 [原生 Middleware API](https://reference.langchain.com/python/deepagents/middleware/patch_tool_calls/PatchToolCallsMiddleware)

- 已有工具結果時保留原樣。已確認取消或中斷的呼叫，以及無執行狀態但已有 ID 的格式錯誤呼叫，會補上同 ID 的錯誤 `ToolMessage`。
- 等待、執行中、狀態未知、已完成但結果尚未寫入的呼叫會保留為待處理。缺少 ID 的呼叫也會讓 `ready_for_model` 為 `False`，由呼叫端先處理再送模型。
- 以同一快照重算會得到相同的修補訊息 ID。以修補後的歷史再次恢復時，已有結果的工具不會再補。此函式只產生快照，若要持久化，呼叫端需用相同歷史與工具狀態版本做條件寫入，遇到競爭更新時重新取得快照。 [恢復 adapter](../src/agent_hook_framework/middleware/history_repair.py) · [本機測試](../tests/test_history_repair.py)

## 載入並注入 Session Memory

在 session 啟動時，用已限定該 session 存取範圍的 backend 建立 `MemoryMiddleware`，再呼叫 `load_session_memory(middleware, session_id=..., models=...)`。載入會依 `sources` 的順序讀取檔案，並重用原生的 prompt 格式。將回傳的 Hook 加入該 session 的 Dispatcher，每次建立 `ModelRequestContext` 時填入相同的 `session_id`。實驗 Activity 也可透過 `ModelCall.session_id` 傳遞。 [原生 MemoryMiddleware API](https://reference.langchain.com/python/deepagents/middleware/memory/MemoryMiddleware)

同一 session 共用已載入的快照，每輪只投影到當次 system prompt。當次請求重複分派時會保留單份記憶。其他 session 的請求會被拒絕。要讀到檔案更新時，重新呼叫載入函式取得新快照。使用 Anthropic prompt caching 時，先加入靜態快取標記再加 Memory Hook，讓動態記憶有自己的快取標記。 [實作](../src/agent_hook_framework/middleware/session_memory.py) · [本機驗收](../tests/test_session_memory.py)

## 直接使用 Dispatcher

`HookDispatcher` 接受同一份模型和工具 Hook 清單，依各 Hook 點的註冊順序執行。Transform 回傳同型別 Context，Event 回傳 `None` 並取得獨立的資料副本。呼叫識別由呼叫端提供，會保留至分派結束。

模型回傳後，以回應、tool calls、usage、provider metadata 和可取得的 refusal／error 資訊組成 `ModelResponseContext`，呼叫 `await dispatcher.after_model(context)`，再使用回傳的 Context 產生既有 Activity 輸出。

工具呼叫端先建立 `ToolRequestContext` 並呼叫 `await dispatcher.before_tool(context)`，以回傳的參數執行工具。如果回傳的是 `ToolResponseContext`，表示 Hook 已經回應，請略過工具，直接交給 `after_tool`。工具完成後，用結果、結果 metadata 和原本的呼叫識別建立 `ToolResponseContext`，再呼叫 `await dispatcher.after_tool(context)`。兩個工具 Context 都需要 `tool_call_id` 與邏輯呼叫的 `invocation_id`。 [模型與工具呼叫測試](../tests/test_core.py)

## 本機 Deep Agents Runtime

`create_local_agent(model, dispatcher=..., **options)` 將四個 Hook 接到 Deep Agents 的 async model/tool 呼叫，保持原生工具、子代理、摘要狀態及 `Command` 更新。以 `await agent.ainvoke(...)` 執行，並在 config 傳入穩定的 `thread_id`。傳入 `backend`、`permissions`、`skills`、`subagents` 或 `interrupt_on` 啟用對應能力，`todo=True` 加入 `TodoListMiddleware`。可傳入 `checkpointer`，預設是本機記憶體 checkpoint。 [本機入口](../src/agent_hook_framework/integrations/deepagents.py)

審批中的工具參數應在 `after_model` 設定，讓 review 可看到實際要執行的內容。若 `before_tool` 試圖改寫已進入審批流程的參數，執行會回報工具錯誤。一般工具仍可在 `before_tool` 轉換參數。模型切換時，執行層從發出工具呼叫的模型取得同一份排除規則。 [本機驗收](../tests/test_local_agent.py) · [原生審批說明](https://docs.langchain.com/oss/python/deepagents/human-in-the-loop)

完整的行為驗收見[第一階段完成紀錄](plan.md#6-常用-deep-agents-middleware-驗收清單)，測試指令見[開發說明](development.md#執行測試)。
