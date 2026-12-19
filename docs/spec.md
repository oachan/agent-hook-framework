# Agent Hook Framework 規格

依據 [實作意圖](intent.md)。文件描述 MVP 與首個 adapter PoC 的預期行為。平台 Activity schema 與目標套件版本尚待確認，Context 欄位是語義需求，實際欄名與映射在整合時定案。

## Hook Core 與平台整合

| ID | 需求 | 驗收 |
| --- | --- | --- |
| CORE-1 | 提供 `before_model`、`after_model`、`before_tool`、`after_tool` 四個型別化 Hook 點。Core 介面可在未安裝 Temporal、Deep Agents 或 LangGraph 的環境使用。 | 在只有 Core 所需相依的環境執行單元測試，涵蓋四個 Hook 點。 |
| CORE-2 | Worker 啟動時以同一份 Hook 清單註冊，Dispatcher 依註冊順序呼叫有實作該點的 Hook。Transform Hook 回傳同型別 Context；Event Hook 觀察當前 Context，資料不因觀察而改變。 | 串接兩個 Transform Hook，第二個收到第一個的回傳值。插入 Event Hook，確認它看到當時的值且後續資料一致。省略部分 Hook 點的物件仍可註冊。 |
| CTX-1 | 每次呼叫分開持有 Context。執行、Agent 與邏輯呼叫識別由整合層映射，Hook 視為唯讀。`before_model` 處理當次 request projection，持久 Agent history 由平台管理。 | 兩次併發呼叫使用同一 Dispatcher，輸出與識別各自對應。轉換結構化 content block 後，原始 history 的巢狀資料仍完整。 |
| INT-1 | Hook 在原 Model／Tool Activity 同一執行嘗試內運作。平台保有模型／工具執行及 Retry／Timeout 的控制權。維持既有 Workflow、Activity 名稱與輸入輸出契約。 | 對照零 Hook 時的既有 Activity 呼叫與回傳。加入一個 Hook 時，只需變更 Worker 的組合設定。 |
| INT-2 | 有副作用的工具使用跨重試穩定的邏輯呼叫 ID 於工具端去重。觀測失敗與必要驗證失敗的處理由平台整合層決定。 | 令工具完成寫入、`after_tool` 失敗並重試。確認重試沿用同一 ID，持久結果只有一次寫入。另驗證觀測告警可保留成功結果，規則拒絕依平台錯誤分類處理。 |

### Context 語義

| Hook 點 | 資料 |
| --- | --- |
| `before_model` | 結構化 messages、system message／content blocks、tool schemas、模型參數、實際模型識別與 capability profile、provider extensions。 |
| `after_model` | 模型回應、tool calls、usage、provider metadata，以及可供整合層辨識的 refusal／error 資訊。 |
| `before_tool` | 工具名稱、arguments、`tool_call_id`、邏輯呼叫識別。 |
| `after_tool` | 工具結果、結果 metadata、`tool_call_id`、邏輯呼叫識別。 |

## 首個 Middleware Adapter

| ID | 需求 | 驗收 |
| --- | --- | --- |
| ADP-1 | `UnsupportedContentMiddleware` 使用具名 adapter，在最終模型選定後執行一次 `before_model` request 轉換。 | 固定同一段文字與圖片輸入，用 stub 模型記錄原生 middleware 和 adapter 收到的最終 request。文字模型收到等價的替代文字，多模態模型保留原圖與原有順序。 |
| ADP-2 | 轉換只作用於當次 request。支援範圍根據目標 Deep Agents 版本與 middleware 類別驗證。 | 對同一歷史依序使用文字與多模態 profile。第二次送出原始圖片，原始歷史在兩次呼叫前後相同。未支援的類別或版本在註冊時明確失敗。 |

## 整合前待確認

- 平台 Model／Tool Activity 的實際註冊入口、輸入輸出 schema、錯誤分類，以及既有的 Retry／Timeout 行為。
- 邏輯呼叫 ID 的來源與穩定範圍，以及目標工具如何原子去重或取回前次成功結果。這兩點會影響 `INT-2` 是否能在正式環境驗收。
- 公司使用的 Deep Agents／LangChain 版本、模型選擇順序與 capability profile 來源。版本未確認時，本機對照只支持該次實驗環境的結論。

`PatchToolCallsMiddleware` 已在模擬環境定義 resume 行為。恢復 adapter 接受完整歷史和同一快照的工具狀態，僅修補已取消或中斷的工具呼叫，以及無執行狀態且有 ID 的格式錯誤呼叫。回傳快照、待處理呼叫與模型可執行狀態。正式持久化依平台的版本化寫入機制整合。 [恢復契約](../README.md#恢復時修補工具歷史)

`MemoryMiddleware` 在 session 啟動時從指定 backend 載入快照，`before_model` 使用唯讀的 `session_id` 進行綁定檢查後，將記憶投影到當次 system prompt。以本機命名空間與模擬 Activity 驗證隔離及重複注入。正式環境的授權、持久化與更新時機由 session 層和 backend 管理。 [載入與注入契約](../README.md#載入並注入-session-memory)

本機 Deep Agents runtime 在模型與工具呼叫邊界使用同一份 Hook Core。檔案、技能、子代理、摘要、審批與待辦延續原生 backend、狀態更新與 checkpoint 語義。審批工具的參數調整必須發生在 review 前，工具執行沿用已審查的內容。 [Runtime 用法](../README.md#本機-deep-agents-runtime) · [驗收清單](plan.md#6-常用-deep-agents-middleware-驗收清單)
