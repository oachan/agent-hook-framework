# 技能目錄與按需載入

對應 [issue #2](https://github.com/oachan/agent-hook-framework/issues/2) 的主實驗。結論：重現 `SkillsMiddleware` 的「先看目錄、需要時才讀全文」要 Hook 與 Tool 合作。Hook 讓模型知道有哪些技能，Tool 負責取回內容並檢查允許清單。

## 用法

技能沿用 Deep Agents 的目錄格式，每個技能一個 `skills/<名稱>/SKILL.md`（檔頭需有 `name` 與 `description`）。

```python
from agent_hook_framework.skills import FilterResultHook, Skills

skills = Skills.from_directory("skills").select("order_summary")

hooks = [skills.catalog_hook(), FilterResultHook([r"09\d{2}-\d{3}-\d{3}"])]
tools = [skills.read_tool()]
```

- `select()` 就是這個 Profile 的允許清單。目錄與 Tool 都由同一份技能產生，不會不一致。名稱打錯時會在建立時列出可用名稱。
- 技能也可直接寫在程式裡：`Skills([Skill("order_summary", "何時使用", "完整指引")])`。`from_directory()` 需要 PyYAML，已隨 `deepagents` extra 安裝。
- `description` 是模型判斷要不要讀取的唯一依據，請寫「何時使用」。
- `FilterResultHook` 以正規表示式遮蔽工具結果，`tools=[...]` 可限定工具。它不處理字典的鍵與 `result_metadata`。需要觀察遮蔽後結果的 Hook 要排在它後面。
- `ReadSkill` 的設定包含技能全文，因此會隨 Profile 一起傳送與保存。技能內容不要放機密。

## 行為矩陣

測試替身固定最多三輪，各組只換 `hooks` 與 `tools`。模型是只依可見文字決定的腳本，不代表真實模型的選擇能力。版本：Deep Agents 0.7.53。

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

### 與原生的差異

- 原生用 `read_file` 讀路徑，可分段讀取，也能讀技能附帶的檔案。`ReadSkill` 只回傳 `SKILL.md` 本文，不含檔頭。
- 原生的技能來自 backend，可依 session 變動。這裡在建立 Profile 時固定。
- 未提供原生的固定載入技能與隨技能開放工具。

### 需要平台提供

- `before_model` 能改寫當次 system message，並看得到工具 schema。若僅唯讀，B 與 D 不成立。
- Tool 能帶每個 Profile 各自的設定。若 Tool 只是全域函式，無法套用不同的允許清單。
- `after_tool` 能改寫回傳模型的結果，且平台在此之前不記錄原始輸出。

尚未執行：真實模型的 C、D 對照（含 token 與誤用率），以及圖文轉換、工具排除、人工審批三個邊界案例。

## 重跑

```sh
uv sync --locked --extra deepagents
PYTHONPATH=src:tests .venv/bin/python -m unittest -v test_skills
```

[實作](../src/agent_hook_framework/skills.py) · [測試](../tests/test_skills.py) · [測試替身](../tests/profile_double.py)
