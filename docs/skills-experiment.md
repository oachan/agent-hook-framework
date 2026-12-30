# 技能目錄與按需載入實驗

對應 [issue #2](https://github.com/oachan/agent-hook-framework/issues/2) 的主實驗。結論：重現 `SkillsMiddleware` 的「先看目錄、需要時才讀全文」要 Hook 與 Tool 合作。Hook 讓模型知道有哪些技能，Tool 負責取回內容並檢查允許清單。寫法見[使用說明](usage.md#按需載入)。

## 試跑

先照 [README](../README.md#五分鐘試跑) 啟動服務、安裝套件並載入 `dev.env`。如果訂單範例的 Worker 還在執行，先按 Ctrl+C 停止，因為兩者使用同一個 queue。再啟動 Worker：

```sh
uv run --no-sync python -m agent_hook_framework.worker --app agent_hook_framework.examples.on_demand_skills.capabilities
```

另一個終端機載入 `dev.env` 後，可直接比較四組：

```sh
run() { uv run --no-sync python -m agent_hook_framework.examples.on_demand_skills.run "$@"; }
run --no-catalog --no-reader        # A
run --no-reader                     # B
run --no-catalog                    # C，未點名技能
run                                 # D
run "請用 refund_policy 回答"        # 要求不允許的技能
```

示範模型可離線使用。只有 D 會讀取技能並回答識別碼 `FMT-7Q2X`。

## 行為矩陣

「模擬結果」欄使用測試替身，固定最多三輪，各組只換 `hooks` 與 `tools`。模型是只依可見文字決定的腳本，不代表真實模型的選擇能力。版本：Deep Agents 0.7.53。

| 案例 | 模擬結果 | 原生 Deep Agents | 判定 |
| --- | --- | --- | --- |
| A 空 Profile | 沒有目錄與工具，取不到識別碼 | 不適用 | 基準 |
| B 只有 Hook | 每次請求恰有一份名稱與簡述，不含全文，取不到識別碼 | 不適用 | Hook 足以提供目錄 |
| C 只有 Tool | 任務點名技能時可取得全文，未點名時找不到 | 不適用 | Tool 足以載入已知技能 |
| D Hook + Tool | 第一輪看見目錄並要求讀取，第二輪以同一 call ID 收到全文 | 輪數、答案與 call ID 相同 | 需兩者，部分等價 |
| 無關任務 | 不讀取，模型只呼叫一次 | 相同 | 部分等價 |
| 無權限技能 | Tool 進入一次，不回傳內容，也不透露該技能是否存在 | 以路徑規則拒絕讀取，但目錄仍列出該技能 | Tool 足夠 |
| 兩個 Profile 並行 | 目錄與內容互不出現 | 未測 | 設定各自獨立 |
| 結果過濾 | 模型與可見歷史只有遮蔽後內容。Tool 原始輸出與排在前面的 Hook 仍看得到原文 | 未測 | Hook 可改寫模型所見，不等於全面遮蔽 |

A–D、無權限技能、並行隔離與結果過濾另在自建 MVP（真實 Temporal 與 PostgreSQL）跑過，結論相同。

### 與原生的差異

- 原生用 `read_file` 讀路徑，可分段讀取，也能讀圖片。`ReadSkill` 依技能名稱與相對路徑回傳整份文字，`SKILL.md` 不含檔頭。附檔對照見[能力封裝](capability-packaging.md#做成套件交給其他專案)。
- 原生的技能來自 backend，可依 session 變動。這裡在建立 Profile 時固定。
- 未提供原生的固定載入技能與隨技能開放工具。

### 依賴的執行環境能力

`agent.profile()` MVP 已符合以下三項。移到其他執行環境時要逐項確認：

- `before_model` 能改寫當次 system message，並看得到工具 schema。若僅唯讀，B 與 D 不成立。
- Tool 能帶每個 Profile 各自的設定。若 Tool 只是全域函式，無法套用不同的允許清單。
- `after_tool` 能改寫回傳模型的結果，且執行環境在此之前不記錄原始輸出。

尚未執行：真實模型的 C、D 對照（含 token 與誤用率）。

## 邊界案例

同一個測試替身，模型固定要求被限制的工具。

| 案例 | 模擬結果 | 判定 |
| --- | --- | --- |
| 圖文轉換 | 文字模型收到替代文字，多模態模型收到原圖，兩者都與原生 middleware 送出的內容相同，歷史保留原圖 | Hook 足夠，前提是可改寫訊息並看得到最終模型能力 |
| 圖文轉換，Hook 唯讀 | 原圖仍送給文字模型 | 需執行環境補足 |
| 圖文轉換，缺模型能力資訊 | Hook 報錯，模型不會被呼叫 | 需執行環境補足 |
| 工具排除，只隱藏宣告 | 模型仍可硬呼叫：工具進入 1 次，寫入 1 次 | 隱藏不等於授權 |
| 工具排除，`before_tool` 攔截 | 進入 0 次，寫入 0 次，以同一 call ID 回傳錯誤 | Hook 足夠，前提是執行環境把 Hook 的拒絕轉成工具錯誤 |
| 工具排除，Tool 自行拒絕 | 進入 1 次，寫入 0 次 | Tool 足夠防止寫入，但不等於攔截 |
| 人工審批 | Hook 能拒絕執行（進入 0 次），可[讓任務繼續](usage.md#由-hook-直接回應)或結束，但沒有可供核准後恢復的狀態 | 需執行環境提供暫停、保存待審參數與恢復。拒絕不等於審批 |

原生審批的暫停、修改與恢復由[既有測試](../tests/test_local_agent.py)驗證。

## 重跑

```sh
uv sync --locked --extra deepagents
PYTHONPATH=tests uv run --no-sync python -m unittest -v test_skills test_boundaries

# 完整流程：先啟動服務並載入 dev.env
uv sync --locked --extra deepagents --extra runtime
PYTHONPATH=tests uv run --no-sync python -m unittest -v test_skills_runtime
```

[實作](../src/agent_hook_framework/skills.py) · [主實驗測試](../tests/test_skills.py) · [邊界測試](../tests/test_boundaries.py) · [完整流程測試](../tests/test_skills_runtime.py) · [測試替身](../tests/profile_double.py)
