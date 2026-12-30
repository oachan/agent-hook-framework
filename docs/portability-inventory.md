# 拿掉 Deep Agents 後，六項能力會失去什麼

對應 [issue #8](https://github.com/oachan/agent-hook-framework/issues/8) 的「優先盤點」。版本：Deep Agents 0.7.53。

**結論：六項都不能只靠四個 Hook 完整移植。** Hook 能改寫模型看到的內容，也能檢查或拒絕工具呼叫，但不會執行工具、保存資料或啟動另一個 Agent。

| 能力 | 判定 | 最少要補什麼 |
| --- | --- | --- |
| Skill 讀取 | 需附帶工具 | 讀取 Tool。內容固定時不需要儲存服務 |
| Backend | 需附帶服務與工具 | 檔案儲存、讀寫 Tool、每次任務的範圍 |
| Summary | 需附帶工具或服務 | 由模型寫摘要時，一個 Tool 就夠。自動產生時需要摘要模型與儲存 |
| Compaction，自動觸發 | 需附帶服務 | 摘要模型，以及摘要與截斷位置的儲存 |
| Compaction，工具觸發 | 需附帶工具 | 摘要放在 Tool 參數，由 Hook 從對話紀錄取回，見 [`compaction()`](usage.md#壓縮長對話) |
| Subagent | 需保留某個 runtime | 由 Tool 啟動子 Agent，無法只靠 Hook |
| History | 需保留某個 runtime | 可接續的對話與工具執行狀態 |

## 證據等級

| 標記 | 意義 |
| --- | --- |
| 原生 | 以腳本模型執行真正的 Deep Agents |
| MVP | 以腳本模型在真實 Temporal 與 PostgreSQL 執行 `agent.profile()` |
| 模擬 | 只使用 Hook Dispatcher 或[測試替身](../tests/profile_double.py) |
| 推論 | 讀原始碼得出，沒有執行 |

腳本模型只驗證資料流，不代表真實模型會做出相同選擇。

## Backend

| 比較 | 第一個差異 | 證據 |
| --- | --- | --- |
| 原生 | 可讀寫檔案、外移並取回大結果，不同 session 的檔案互相隔離 | 原生，[既有測試](../tests/test_local_agent.py) |
| 只有 Hook | 能把大結果換成代號，但模型要取回時沒有工具可用 | 模擬 |
| Hook + 讀取 Tool | 可以取回 | 模擬、MVP |
| 兩次任務共用儲存 | **反例**：以 `tool_call_id` 當代號時，第二次任務讀到第一次的報告 | MVP |
| Tool 以 `run_id` 區分，不需要 Hook | 其他任務讀不到，自己的任務仍可取回 | MVP |
| 任務接續成新的執行後再取回 | 以 `run_id` 存放的內容仍可取回 | MVP |

- **資料與授權**：原生由 backend 持有資料，並以 `permissions` 限制路徑。移植後由儲存服務持有，授權要由 Tool 檢查。
- **任務範圍**：Tool 宣告 `agent.ToolContext` 就能取得 `run_id`，見[使用說明](usage.md#分開每次任務的資料)。初次盤點時還沒有這個介面，只能由 Hook 填入，漏掛就失去隔離。
- **不要用 `execution_id` 當範圍**：它是 Temporal 的 run ID，長任務接續後會改變。初次盤點的做法因此取不回先前外移的內容（已重現）。

## Subagent

| 比較 | 第一個差異 | 證據 |
| --- | --- | --- |
| 原生 | 子 Agent 有自己的訊息與工具，結果回到原本的 `task` 呼叫 | 原生，[既有測試](../tests/test_local_agent.py) |
| 只有 Hook | **反例**：沒有 `task` 工具，呼叫直接被拒絕，`before_tool` 也不會執行 | 模擬 |
| Tool 內啟動子 Agent | 上下文與工具隔離，結果以同一個 call ID 送回 | 模擬、MVP |

- **這是第二個 runtime**：Tool 內呼叫 `agent.profile(...).run()` 會另外啟動一個 Workflow，不是單純的 Hook 移植。
- **父 Agent 的 Hook 管不到子 Agent**：原生與 MVP 都只看得到委派呼叫。稽核或遮蔽必須在子 Agent 再掛一次。
- **同一輪的委派**：MVP 依序執行（MVP）；原生會並行（推論）。
- **時間與重試**：子任務受單一步驟 5 分鐘上限約束。委派 Tool 未標示可重複執行時只嘗試一次。
- **打包與中斷**：[能力實驗](capability-experiments.md#子-agent)把多個子 Agent 封裝成一份。Worker 中斷時父任務結果不明，子任務仍會自行做完（MVP）。
- **不會搬過來的行為**：原生會把 `files` 等共享狀態傳給子 Agent 再合併回來，也能讓子 Agent 沿用父對話（推論）。

## History

| 比較 | 第一個差異 | 證據 |
| --- | --- | --- |
| 原生，重建 Agent 並沿用 checkpointer | 對話與工具結果都接續 | 原生 |
| 原生，換掉 checkpointer | **反例**：同一個 `thread_id` 也看不到先前的對話 | 原生 |
| MVP，同一個 Agent 執行兩次 | 第二次只有自己的訊息，兩次的 session 不同 | MVP |
| Hook 只看訊息來修補 | **反例**：把仍在執行的呼叫補成失敗，而且修補沒有寫回歷史 | 模擬 |
| 修補時提供工具狀態 | 執行中的呼叫保留為待處理 | 模擬，[完整案例](../tests/test_history_repair.py) |

- 原生的 `PatchToolCallsMiddleware` 同樣只看訊息，也會把執行中的呼叫標成失敗。它假設恢復時已沒有工具在執行。
- MVP 在**同一次任務內**可換 Worker 接續，且不重做已完成的工具（[既有測試](../tests/test_agent_runtime.py)）。缺少的是跨任務對話。

## Summary

| 比較 | 第一個差異 | 證據 |
| --- | --- | --- |
| 原生 | 達到門檻時多一次模型呼叫，摘要存入 checkpoint | 原生 |
| 只有 Hook，提供現成摘要 | 可以注入，沒有額外呼叫 | 模擬 |
| 只有 Hook，沒有摘要 | **反例**：沒有任何東西產生摘要，完整歷史照送 | 模擬 |
| Hook + 摘要模型 | **反例**：連續兩輪超過門檻，就產生兩次摘要 | 模擬 |
| 再加上儲存 | 兩輪只產生一次 | 模擬、MVP |
| 由模型寫在 Tool 參數裡 | 不需要摘要模型與儲存，但模型可以不理會提醒 | MVP |

- Hook 自行呼叫的摘要模型不經過 Agent 的模型步驟，費用與失敗要另外記錄（推論）。
- 模型步驟重試時 Hook 會重跑。摘要沒有先存好，就會再產生一次（MVP）。

## Compaction

| 比較 | 第一個差異 | 證據 |
| --- | --- | --- |
| 原生自動觸發，重建後沿用 checkpoint | 沿用同一份摘要與截斷位置，不重複摘要；工具呼叫成對，原文仍在歷史與外移檔案 | 原生 |
| 原生，拿掉摘要狀態 | **反例**：同一份訊息再次產生摘要 | 原生 |
| Hook 依數量裁切 | **反例**：留下工具結果，卻裁掉對應的呼叫 | 模擬 |
| Hook 依配對調整截斷位置 | 呼叫與結果成對 | 模擬 |
| 原生 `compact_conversation` | 可由模型主動觸發；未達自動門檻約一半時不執行 | 原生 |
| 同名的一般 Tool | **反例**：回報已壓縮，下一次請求仍是完整歷史 | 模擬 |
| Tool 收下摘要，Hook 依紀錄裁切 | 下一次請求變短，原文仍保留，重試、換 Worker 與任務接續後相同 | MVP |

- 一般 Tool 只能回傳文字，拿不到對話，也不能修改狀態。所以 [`compaction()`](usage.md#壓縮長對話) 讓模型把摘要寫在參數裡，再由 `before_model` 裁切。與原生的差異見[能力實驗](capability-experiments.md#對話壓縮)。
- MVP 的 PostgreSQL 保留原文，`before_model` 只改當次請求，因此裁切不會破壞可追溯性。

## Skill 讀取

| 階段 | 原生 | `skills()` 能力 | 證據 |
| --- | --- | --- | --- |
| 探索 | session 第一次執行時讀取，之後目錄固定 | 建立 profile 時固定 | 原生、MVP |
| 選用 | 模型依目錄決定 | 相同 | 原生、MVP |
| 讀 `SKILL.md` | `read_file` 每次讀目前內容。檔案刪除後，目錄仍列出，讀取則失敗 | `read_skill` 讀固定內容 | 原生、MVP |
| 相對路徑附檔 | 以 `read_file` 讀取 | 以 `read_skill` 的 `file` 參數讀取，支援 100 KB 以內的 UTF-8 文字附檔 | 原生；`skills()` 為模擬，[封裝測試](../tests/test_packaged_harness.py) |
| 跨 session | 另一個 session 讀不到檔案 | 沒有 session 概念，同一 profile 的任務都讀同一份 | 原生；`skills()` 為推論 |
| 來源不存在 | 照常執行，目錄為空。檔案系統 backend 會在提示加入警告，`StateBackend` 不會 | 建立時報錯 | 原生；`skills()` 直接測試 |

只有 Hook 時，**反例**是模型看得到目錄卻讀不到全文，見[技能實驗](skills-experiment.md#行為矩陣)的 B 組。依使用者變動的技能，需要另外建立 profile，或改用有範圍檢查的儲存服務。

## 怎麼選

- **只改寫模型看到的內容**：Hook，例如注入現成摘要。
- **資料固定，但要按需取用**：Hook 加 Tool，例如 Skills。
- **資料會跨輪或跨任務保存**：再附帶儲存服務，並確認每次任務的範圍由誰決定。
- **狀態只屬於單次任務**：Hook 加 Tool，狀態放在對話紀錄，例如對話壓縮與待辦清單。
- **需要可恢復的委派或跨任務對話**：目前建議保留 Deep Agents，以 [`create_local_agent()`](middleware.md#本機-deep-agents-runtime) 執行。

需要重複執行或跳過原呼叫的 wrap middleware 見[封裝實驗](wrap-experiment.md)。各種打包做法的代價見[能力封裝](capability-packaging.md#選擇打包做法)。

## 對應後續階段

以下能力沒有加進 MVP。階段對應是建議，尚未排定。

| 缺少的能力 | 影響 | 階段 |
| --- | --- | --- |
| 跨任務對話與工具狀態、副作用去重 | History、Subagent | 2 |
| 檔案或物件儲存 | Backend、大結果外移 | 3 |
| 並行工具 | 同一輪多個 Subagent | 4 |
| Hook 取得執行環境的模型與儲存 | 自動產生摘要 | 尚未列入 |

## 尚未驗證

- 真實模型的摘要品質、技能選用與 token 用量。
- 使用資料庫的原生 checkpointer。本次以同一程序內的記憶體 checkpointer 重建 Agent。
- 模型回報超過上下文長度後的補救、外移失敗、沿用父對話的子 Agent，以及遠端非同步子 Agent。

## 重跑

先依[開發說明](development.md#執行測試)安裝套件；第二個指令需要啟動服務並載入 `dev.env`。

```sh
PYTHONPATH=tests uv run --no-sync python -m unittest -v test_portability
PYTHONPATH=tests uv run --no-sync python -m unittest -v test_portability_runtime
```

[原生與模擬測試](../tests/test_portability.py) · [MVP 測試](../tests/test_portability_runtime.py)
