# 開發說明

## 專案結構

| 路徑 | 內容 |
| --- | --- |
| [`src/agent_hook_framework/`](../src/agent_hook_framework) | 實作，各層責任見[架構](architecture.md#組成) |
| [`examples/order_support/`](../src/agent_hook_framework/examples/order_support) | `agent.profile()` 的訂單範例 |
| [`examples/on_demand_skills/`](../src/agent_hook_framework/examples/on_demand_skills) | 技能按需載入的範例 |
| [`examples/long_task/`](../src/agent_hook_framework/examples/long_task) | 對話壓縮與待辦清單的範例 |
| [`examples/`](../src/agent_hook_framework/examples) 其他檔案 | 第一階段的實驗 Workflow、Worker 與 Hook |
| [`examples/order_mcp/`](../src/agent_hook_framework/examples/order_mcp) | MCP 範例與可重用的測試 Server |
| [`examples/order_skills/`](../examples/order_skills) | 可安裝的技能套件範例 |
| [`examples/portable_guides/`](../examples/portable_guides) | 把 Pydantic AI 與 LangGraph 的成果打包的範例 |
| [`packages/portable_hooks/`](../packages/portable_hooks) | 不綁平台的 Hook 能力，可單獨安裝 |
| [`main.py`](../main.py) | 本機 Deep Agents 示範，不需要 Docker |
| [`tests/`](../tests) | 測試 |

## 執行測試

在專案根目錄執行。模型都是測試替身，不需要 API key。

**完整測試**，需要 Docker：

```sh
docker compose up -d
uv sync --locked --extra runtime --extra deepagents --extra temporal --extra mcp
set -a; . ./dev.env; set +a
uv run --no-sync python -m unittest discover -s tests -v
```

`test_temporal_integration` 使用 `TEMPORAL_ADDRESS` 指定的服務。沒有設定時，改由 Temporal SDK 下載開發伺服器，需要能連到 `temporal.download`。

**不需要服務的測試**：

```sh
uv sync --locked --extra deepagents
uv run --no-sync python -m unittest discover -s tests -v
```

缺少套件或環境變數的測試會自動跳過，請留意結果中的 `skipped`。

**只跑一部分**：在指令中列出模組，並讓 Python 找得到 `tests/`。

```sh
PYTHONPATH=tests uv run --no-sync python -m unittest -v test_core
```

| 範圍 | 模組 |
| --- | --- |
| Hook Core | `test_core` |
| Profile 檢查與執行 | `test_agent_profile`、`test_agent_runtime` |
| 能力、技能與邊界案例 | `test_capabilities`、`test_packaged_harness`、`test_skills`、`test_boundaries`、`test_skills_runtime` |
| 多個能力的組合，見[檢查項目](capability-packaging.md#組合時的檢查) | `test_capabilities`、`test_composition_runtime` |
| Deep Agents adapter | `test_deepagents_adapter`、`test_middleware_compatibility`、`test_history_repair`、`test_session_memory` |
| 本機 Deep Agents | `test_local_agent` |
| 六項能力的移植，見[盤點](portability-inventory.md)；任務識別 | `test_portability`、`test_portability_runtime` |
| wrap middleware 封裝，見[實驗結果](wrap-experiment.md) | `test_wrap_runtime` |
| 對話壓縮與待辦清單 | `test_conversation`、`test_conversation_runtime` |
| Memory、子 Agent、摘要與模型 middleware，見[實驗結果](capability-experiments.md) | `test_experiments_runtime` |
| MCP 工具，見[範圍與對照](mcp.md) | `test_mcp`、`test_mcp_runtime` |
| 不綁平台的 Hook 能力，見[說明](portable-hooks.md) | `test_portable_hooks`、`test_portable_hooks_runtime`、`test_portable_skills_runtime` |
| 只靠自訂 Tool 的檢查、遮蔽與技能目錄，見[說明](tool-guards.md) | `test_guards`、`test_guards_runtime` |
| Pydantic AI 與 LangGraph 的打包，見[對照與額外套件](framework-portability.md#重跑) | `test_guides_pydantic_runtime`、`test_guides_graph_runtime` |
| 實驗 Worker | `test_temporal_integration` |

名稱以 `_runtime` 結尾的模組需要先啟動服務並載入 `dev.env`。

## 開發新能力的檢查清單

以[平台 Hook 最低需求與封裝指引](platform-hooks.md)為準。正式平台的行為仍未確認，設計時不要假設 Hook 的回傳值一定會生效。

1. **選做法**：對照[能力相容性矩陣](platform-hooks.md#能力相容性矩陣)。自訂 Tool 能完成的，不依賴 Hook 改寫或阻擋。
2. **分三層**：業務規則寫成只收純資料的函式，接合層只轉換格式，能力工廠用同一份設定產生 Hook 與 Tool。
3. **列出權限**：用 [`needs.py`](../packages/portable_hooks/src/portable_hooks/needs.py) 的名稱列出必要條件，缺少時拒絕啟用。無法確認的權限不列入。
4. **驗權位置**：Hook 的順序是先改寫、再檢查、最後才回傳快取。順序無法保證時，把檢查[放進 Tool](tool-guards.md) 或後端。
5. **不只看 `after_tool`**：參數不符、未掛載的工具與一般例外都不會觸發它，見[執行與保存順序](platform-hooks.md#本專案的執行與保存順序)。
6. **驗證效果**：用合成資料比對模型實際收到的請求、工具執行次數與保存內容。Hook 有回傳值不代表已生效。
7. **說明限制**：寫出條件不足時還能保留什麼，並區分已實測、推論與未確認，再更新矩陣。

## 移植 Deep Agents middleware 時的參考

Pydantic AI 官方的 [Deep Agents Mapping](https://github.com/pydantic/skills/blob/main/plugins/ai/skills/migrating-langchain-to-pydantic-ai/references/DEEP-AGENTS-MAPPING.md) 整理了哪些行為可交給 Hooks、Toolset 或 Harness 能力處理。移植前先固定套件版本，記錄模型實際收到的 prompt、可見工具，以及主 Agent 和子 Agent 各自的 middleware 順序，再用同一組輸入比對封裝後的行為。

以 `SummarizationMiddleware` 為例，指南列出 `TieredCompaction` 作為候選方案。即使 Hook 能把現成摘要放進本輪請求，仍要驗證誰產生摘要、保存截斷位置，以及恢復後工具呼叫與結果是否成對。這些檢查可參考本專案的[六項能力移植盤點](portability-inventory.md)與 [wrap middleware 實驗](wrap-experiment.md)。指南中的對應關係不代表四個 Hook 就能保留完整行為。

## 本機 Deep Agents 示範

`main.py` 以本機回聲模型跑一次 Deep Agents 呼叫，印出由 `after_model` 加上標記的回應。

```sh
uv sync --locked --extra deepagents
uv run --no-sync python main.py --prompt '驗證 Hook 入口'
```

## 版本

套件版本以 [`pyproject.toml`](../pyproject.toml) 與 [`uv.lock`](../uv.lock) 為準，本機服務版本以 [`compose.yaml`](../compose.yaml) 為準。

Deep Agents adapter 使用 0.7.53 的內部函式，註冊時會檢查版本。升級 Deep Agents 前，先重跑 Deep Agents adapter 的測試，確認結果仍與原生 middleware 相同。
