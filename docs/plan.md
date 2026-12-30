# 第一階段完成紀錄

> 這是 `agent.profile()` MVP 之前的紀錄，不是目前的計畫。完成狀態指本機的 Deep Agents 整合與[實驗 Worker](../src/agent_hook_framework/examples/worker.py)，不代表 `agent.profile()` 支援相同功能，例如有副作用工具的去重。目前的功能見[使用說明](usage.md)，後續工作見 [GitHub issues](https://github.com/oachan/agent-hook-framework/issues)。

當時以本機實驗 Worker 模擬平台，結果來自本機 Temporal Server、真實 Worker、stub 模型與 SQLite 工具的測試。文中的 `CORE-1` 等代號見[架構](architecture.md#規則)。

## 1. 取得整合基準並提早驗證 request 契約

- [x] 確認實驗 Worker 和 Model／Tool Activity 基準，記錄名稱、輸入輸出、Retry／Timeout、錯誤分類及邏輯呼叫 ID 來源，並對照零 Hook 時的呼叫內容、輸出與 Activity 名稱。對應 `INT-1`、`INT-2`。
- [x] 確認 Deep Agents／LangChain 實驗版本。用 stub model profiles 和一組圖文 history 記錄原生 `UnsupportedContentMiddleware` 送出的 request。用這組 fixture 驗證 `ModelRequestContext` 能表達 content blocks 與最終模型能力。對應 `CTX-1`、`ADP-1`、`ADP-2`。

既有的 `deepagents-temporal-lab`（不在本 repo）透過 `DeepAgentsPlugin` 註冊 Workflow。實驗改用顯式註冊的 [Worker](../src/agent_hook_framework/examples/worker.py) 與 [Activity 契約](../src/agent_hook_framework/examples/workflow.py)，可直接比對 Hook 前後的行為。

## 2. 完成 Hook Core 與 Temporal MVP

- [x] 實作四個 Hook 點、型別化 Context 與 Dispatcher。驗證空 Hook、部分 Hook 點、Transform 順序、Event 觀察及併發隔離。對應 `CORE-1`、`CORE-2`、`CTX-1` 的 Core 行為。
- [x] 在實驗 Worker 啟動時組合 Hook，在 `agent.model` 和 `agent.tool` 內以 `ActivityHooks` 映射 Context。零 Hook 案例核對 request、回應及 History 的 Activity 名稱。對應 `INT-1`。
- [x] 第一次 SQLite 寫入後讓 `after_tool` 失敗，Temporal 重試沿用同一 ID 並取回已提交結果。另驗證兩個工具實例共用去重紀錄，同 ID 搭配不同 arguments 會回傳不可重試的衝突。對應 `INT-2`。

Core 的四個 Hook 點已完成。10 項 Core 測試可在停用 site-packages 時執行。實驗 Workflow 保有 Activity 名稱、型別和調度權，Retry／Timeout 由 Workflow 設定，Hook 在 Activity 同一次嘗試中執行。

## 3. 驗證 Hook 使用方式

- [x] 在同一 Worker 組合 RAG 注入、Guardrail 與 Observability。測試確認 RAG 保留原 system 訊息、Guardrail 拒絕可直接終止且未寫入、觀測故障留下告警且活動結果成功回傳。對應 `CORE-2`、`INT-1`、`INT-2`。

## 4. 交付首個 Deep Agents Adapter

- [x] 將 `UnsupportedContentMiddleware` adapter 接入實驗 Worker 的同一份 Hook 清單。依鎖定版本與 middleware 類別驗證註冊。對應 `ADP-1`、`ADP-2`。
- [x] 經由 Worker 重跑原生與 adapter 的 request 對照。驗證同一歷史切換文字與多模態模型，在最終模型選定後每次只轉換一次，原歷史保留圖片。版本與執行指令見[開發說明](development.md)。對應 `CTX-1`、`ADP-1`、`ADP-2`。

## 5. 擴充 Middleware 相容性

此階段以本機 request 與假模型驗證，Temporal 與 Activity 採既有模擬設定。

- [x] 加入 Anthropic prompt caching，對照最終模型、system block、TTL、閾值及非 Anthropic 模型行為。
- [x] 加入具名工具排除 adapter，對照工具宣告過濾與呼叫拒絕的錯誤結果。
- [x] 加入 `PatchToolCallsMiddleware` 的 resume adapter，以本機歷史快照和模擬工具狀態驗證平行呼叫、取消、格式錯誤、結果延遲與重複恢復。正式持久化時由呼叫端提供同一快照版本的歷史與工具狀態，並負責條件寫入。

## 6. 常用 Deep Agents Middleware 驗收清單

以專案鎖定的 Python Deep Agents 版本為對照。下列 12 項均有可重跑的本機行為測試。Temporal 與 Activity 沿用實驗環境，檔案、技能、子代理、摘要、審批與待辦透過本機 Deep Agents runtime 驗收。 [使用與重跑方式](middleware.md#本機-deep-agents-runtime)

### 預設與依模型啟用

- [x] **`FilesystemMiddleware`**：模型能透過指定 backend 列出、讀取、寫入及編輯檔案。大型工具結果可外移並取回，拒絕越權操作，且不同 session 的檔案彼此隔離。 [本機驗收](../tests/test_local_agent.py)
- [x] **`SubAgentMiddleware`**：父 agent 能透過 `task` 委派子任務，子 agent 使用自己的上下文與工具設定，結果能回到正確的父呼叫。 [本機驗收](../tests/test_local_agent.py)
- [x] **`SummarizationMiddleware`**：達到設定門檻才觸發摘要，摘要存入 checkpoint，下一次模型呼叫仍保有工具呼叫與結果的配對。 [本機驗收](../tests/test_local_agent.py)
- [x] **`PatchToolCallsMiddleware`**：恢復時修補已中斷或取消的呼叫，保留仍在執行的平行呼叫。可對照原生錯誤結果，且重複恢復不重複補寫。 [恢復測試](../tests/test_history_repair.py)
- [x] **`UnsupportedContentMiddleware`**：文字模型收到替代文字，支援圖片的模型收到原始圖片。切換模型後依最終能力處理，持久歷史保留原始內容。 [原生對照](../tests/test_deepagents_adapter.py)
- [x] **`ModelRefusalMiddleware`**：辨識拒絕並保留原生原因。設定 fallback 時可切到後備模型，無可用後備時傳回不可重試的拒絕。 [原生對照與模擬 Activity](../tests/test_middleware_compatibility.py)
- [x] **Provider prompt caching（Anthropic）**：切換模型時只對符合條件的請求套用 TTL 與快取標記。System blocks、請求參數及註冊 `BaseTool` 的快取標記均已與原生對照。 [原生對照](../tests/test_middleware_compatibility.py)
- [x] **`_ToolExclusionMiddleware`**：以最終模型的 profile 決定排除清單。工具宣告和執行使用相同清單，直接呼叫被排除的工具會得到等價的錯誤。 [原生對照](../tests/test_middleware_compatibility.py) · [本機驗收](../tests/test_local_agent.py)

### 常見選配

- [x] **`MemoryMiddleware`**：以指定來源載入並注入 session 記憶，跨 session 資料隔離，重複呼叫模型時維持單份注入。已對照原生 prompt、驗證 Anthropic 快取順序，並用模擬 Activity 驗證 session 傳遞。 [本機測試](../tests/test_session_memory.py)
- [x] **`SkillsMiddleware`**：從指定來源載入技能清單，選用時取得對應內容。測試確認技能只出現在有該檔案的 session。 [本機驗收](../tests/test_local_agent.py)
- [x] **`HumanInTheLoopMiddleware`**：審批前暫停，支援核准、修改及拒絕。恢復與重複恢復均維持同一工具呼叫，Hook 改寫已審查參數時會阻擋執行。 [本機驗收](../tests/test_local_agent.py)
- [x] **`TodoListMiddleware`**：透過 `write_todos` 新增及更新任務，多輪呼叫和用同一 checkpoint 重建 agent 後仍使用同一份清單。 [本機驗收](../tests/test_local_agent.py)
