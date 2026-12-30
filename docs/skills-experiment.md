# 技能目錄與按需載入

對應 [issue #2](https://github.com/oachan/agent-hook-framework/issues/2) 的主實驗。結論：重現 `SkillsMiddleware` 的「先看目錄、需要時才讀全文」要 Hook 與 Tool 合作。Hook 讓模型知道有哪些技能，Tool 負責取回內容並檢查允許清單。

## 試跑

先照[執行說明](runtime.md#五分鐘試跑)啟動服務並載入 `dev.env`，再啟動 Worker：

```sh
uv run --no-sync python -m agent_hook_framework.worker --app agent_hook_framework.examples.on_demand_skills.capabilities
```

另一個終端機載入 `dev.env` 後，可直接比較四組：

```sh
run="uv run --no-sync python -m agent_hook_framework.examples.on_demand_skills.run"
$run --no-catalog --no-reader        # A
$run --no-reader                     # B
$run --no-catalog                    # C，未點名技能
$run                                 # D
$run "請用 refund_policy 回答"        # 要求不允許的技能
```

示範模型可離線使用。只有 D 會讀取技能並回答識別碼 `FMT-7Q2X`。

## 用法

技能沿用 Deep Agents 的目錄格式，每個技能一個 `skills/<名稱>/SKILL.md`（檔頭需有 `name` 與 `description`）。

```python
from agent_hook_framework import agent
from agent_hook_framework.skills import FilterResultHook, Skills

skills = Skills.from_directory("skills").select("order_summary")

assistant = agent.profile(
    hooks=[skills.catalog_hook(), FilterResultHook([r"09\d{2}-\d{3}-\d{3}"])],
    tools=[skills.read_tool()],
)
```

- Worker 的 `--app` 模組要匯入 `agent_hook_framework.skills`，Hook 與 Tool 才會註冊。技能內容隨任務傳送，新增或修改技能不必重啟 Worker。
- 匯入後 `read_skill` 這個 Tool 名稱即被占用，自己的 Tool 請用其他名稱。
- `select()` 就是這個 Profile 的允許清單。目錄與 Tool 都由同一份技能產生，不會不一致。名稱打錯時會在建立時列出可用名稱。
- 技能也可直接寫在程式裡：`Skills([Skill("order_summary", "何時使用", "完整指引")])`。`from_directory()` 需要 PyYAML，已隨 `runtime` 與 `deepagents` extra 安裝。
- `description` 是模型判斷要不要讀取的唯一依據，請寫「何時使用」。
- `FilterResultHook` 以正規表示式遮蔽工具結果，`tools=[...]` 可限定工具。它不處理字典的鍵與 `result_metadata`。需要觀察遮蔽後結果的 Hook 要排在它後面。
- `ReadSkill` 的設定包含技能全文，因此會隨每次任務存進 PostgreSQL。技能內容不要放機密。

## 行為矩陣

「模擬結果」欄使用測試替身，固定最多三輪，各組只換 `hooks` 與 `tools`。模型是只依可見文字決定的腳本，不代表真實模型的選擇能力。版本：Deep Agents 0.7.53。

| 案例 | 模擬結果 | 原生 Deep Agents | 判定 | 真平台 |
| --- | --- | --- | --- | --- |
| A 空 Profile | 沒有目錄與工具，取不到識別碼 | 不適用 | 基準 | 未跑：尚無平台 |
| B 只有 Hook | 每次請求恰有一份名稱與簡述，不含全文，取不到識別碼 | 不適用 | Hook 足以提供目錄 | 未跑 |
| C 只有 Tool | 任務點名技能時可取得全文，未點名時找不到 | 不適用 | Tool 足以載入已知技能 | 未跑 |
| D Hook + Tool | 第一輪看見目錄並要求讀取，第二輪以同一 call ID 收到全文 | 輪數、答案與 call ID 相同 | 需兩者，部分等價 | 未跑 |
| 無關任務 | 不讀取，模型只呼叫一次 | 相同 | 部分等價 | 未跑 |
| 無權限技能 | Tool 進入一次，不回傳內容，也不透露該技能是否存在 | 以路徑規則拒絕讀取，但目錄仍列出該技能 | Tool 足夠 | 未跑 |
| 兩個 Profile 並行 | 目錄與內容互不出現 | 未測 | 設定各自獨立 | 未跑 |
| 結果過濾 | 模型與可見歷史只有遮蔽後內容。Tool 原始輸出與排在前面的 Hook 仍看得到原文 | 未測 | Hook 可改寫模型所見，不等於全面遮蔽 | 觀測事件：未知 |

A–D、無權限技能、並行隔離與結果過濾另在自建 MVP（真實 Temporal 與 PostgreSQL）跑過，結論相同。「真平台」指公司平台，仍未驗證。

### 與原生的差異

- 原生用 `read_file` 讀路徑，可分段讀取，也能讀技能附帶的檔案。`ReadSkill` 只回傳 `SKILL.md` 本文，不含檔頭。
- 原生的技能來自 backend，可依 session 變動。這裡在建立 Profile 時固定。
- 未提供原生的固定載入技能與隨技能開放工具。

### 需要平台提供

- `before_model` 能改寫當次 system message，並看得到工具 schema。若僅唯讀，B 與 D 不成立。
- Tool 能帶每個 Profile 各自的設定。若 Tool 只是全域函式，無法套用不同的允許清單。
- `after_tool` 能改寫回傳模型的結果，且平台在此之前不記錄原始輸出。

尚未執行：真實模型的 C、D 對照（含 token 與誤用率），以及在真平台重跑下列邊界案例。

## 邊界案例

同一個測試替身，模型固定要求被限制的工具。

| 案例 | 模擬結果 | 判定 |
| --- | --- | --- |
| 圖文轉換 | 文字模型收到替代文字，多模態模型收到原圖，兩者都與原生 middleware 送出的內容相同，歷史保留原圖 | Hook 足夠，前提是可改寫訊息並看得到最終模型能力 |
| 圖文轉換，Hook 唯讀 | 原圖仍送給文字模型 | 需平台補足 |
| 圖文轉換，缺模型能力資訊 | Hook 報錯，模型不會被呼叫 | 需平台補足 |
| 工具排除，只隱藏宣告 | 模型仍可硬呼叫：工具進入 1 次，寫入 1 次 | 隱藏不等於授權 |
| 工具排除，`before_tool` 攔截 | 進入 0 次，寫入 0 次，以同一 call ID 回傳錯誤 | Hook 足夠，前提是平台把 Hook 的拒絕轉成工具錯誤 |
| 工具排除，Tool 自行拒絕 | 進入 1 次，寫入 0 次 | Tool 足夠防止寫入，但不等於攔截 |
| 人工審批 | Hook 能拒絕執行（進入 0 次），但任務隨即結束，沒有可供核准後恢復的狀態 | 需平台提供暫停、保存待審參數與恢復。拒絕不等於審批 |

原生審批的暫停、修改與恢復由[既有測試](../tests/test_local_agent.py)驗證。

## 重跑

```sh
uv sync --locked --extra deepagents
PYTHONPATH=src:tests .venv/bin/python -m unittest -v test_skills test_boundaries

# 完整流程：先啟動服務並載入 dev.env
uv sync --locked --extra deepagents --extra runtime
PYTHONPATH=tests .venv/bin/python -m unittest -v test_skills_runtime
```

[實作](../src/agent_hook_framework/skills.py) · [主實驗測試](../tests/test_skills.py) · [邊界測試](../tests/test_boundaries.py) · [完整流程測試](../tests/test_skills_runtime.py) · [測試替身](../tests/profile_double.py)
