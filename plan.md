# Agent Hook Framework 實作計畫

以 [實作意圖](intent.md) 與 [規格](spec.md) 為準。程式放在 `src/agent_hook_framework/`，行為對照與整合案例放在 `tests/`。

本輪以本機實驗 Worker 模擬平台。下列完成狀態以本機 Temporal Server、真實 Worker、stub 模型與 SQLite 工具的測試結果為準。正式平台接線另依其實際契約驗收。

## 1. 取得整合基準並提早驗證 request 契約

- [x] 確認實驗 Worker 和 Model／Tool Activity 基準，記錄名稱、輸入輸出、Retry／Timeout、錯誤分類及邏輯呼叫 ID 來源，並對照零 Hook 時的呼叫內容、輸出與 Activity 名稱。對應 `INT-1`、`INT-2`。
- [x] 確認 Deep Agents／LangChain 實驗版本。用 stub model profiles 和一組圖文 history 記錄原生 `UnsupportedContentMiddleware` 送出的 request。用這組 fixture 驗證 `ModelRequestContext` 能表達 content blocks 與最終模型能力。對應 `CTX-1`、`ADP-1`、`ADP-2`。

[既有 Temporal lab](../deepagents-temporal-lab/app/worker.py) 透過 `DeepAgentsPlugin` 註冊 Workflow。實驗改用顯式註冊的 [Worker](src/agent_hook_framework/example_worker.py) 與 [Activity 契約](src/agent_hook_framework/example_workflow.py)，可直接比對 Hook 前後的行為。

## 2. 完成 Hook Core 與 Temporal MVP

- [x] 實作四個 Hook 點、型別化 Context 與 Dispatcher。驗證空 Hook、部分 Hook 點、Transform 順序、Event 觀察及併發隔離。對應 `CORE-1`、`CORE-2`、`CTX-1` 的 Core 行為。
- [x] 在實驗 Worker 啟動時組合 Hook，在 `agent.model` 和 `agent.tool` 內以 `ActivityHooks` 映射 Context。零 Hook 案例核對 request、回應及 History 的 Activity 名稱。對應 `INT-1`。
- [x] 第一次 SQLite 寫入後讓 `after_tool` 失敗，Temporal 重試沿用同一 ID 並取回已提交結果。另驗證兩個工具實例共用去重紀錄，同 ID 搭配不同 arguments 會回傳不可重試的衝突。對應 `INT-2`。

Core 的四個 Hook 點已完成。10 項 Core 測試可在停用 site-packages 時執行。實驗 Workflow 保有 Activity 名稱、型別和調度權，Retry／Timeout 由 Workflow 設定，Hook 在 Activity 同一次嘗試中執行。

## 3. 驗證 Hook 使用方式

- [x] 在同一 Worker 組合 RAG 注入、Guardrail 與 Observability。測試確認 RAG 保留原 system 訊息、Guardrail 拒絕可直接終止且未寫入、觀測故障留下告警且活動結果成功回傳。對應 `CORE-2`、`INT-1`、`INT-2`。

## 4. 交付首個 Deep Agents Adapter

- [x] 將 `UnsupportedContentMiddleware` adapter 接入實驗 Worker 的同一份 Hook 清單。依鎖定版本與 middleware 類別驗證註冊。對應 `ADP-1`、`ADP-2`。
- [x] 經由 Worker 重跑原生與 adapter 的 request 對照。驗證同一歷史切換文字與多模態模型，在最終模型選定後每次只轉換一次，原歷史保留圖片。版本與執行指令見 [README](README.md)。對應 `CTX-1`、`ADP-1`、`ADP-2`。

## 5. 擴充 Middleware 相容性

此階段以本機 request 與假模型驗證，Temporal 與 Activity 採既有模擬設定。

- [x] 加入 Anthropic prompt caching，對照最終模型、system block、TTL、閾值及非 Anthropic 模型行為。
- [x] 加入具名工具排除 adapter，對照工具宣告過濾與呼叫拒絕的錯誤結果。
- [x] 加入 `PatchToolCallsMiddleware` 的 resume adapter，以本機歷史快照和模擬工具狀態驗證平行呼叫、取消、格式錯誤、結果延遲與重複恢復。正式持久化時由呼叫端提供同一快照版本的歷史與工具狀態，並負責條件寫入。
