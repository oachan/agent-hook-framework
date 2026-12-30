# 開發說明

## 專案結構

| 路徑 | 內容 |
| --- | --- |
| [`src/agent_hook_framework/`](../src/agent_hook_framework) | 實作，各層責任見[架構](architecture.md#組成) |
| [`examples/order_support/`](../src/agent_hook_framework/examples/order_support) | `agent.profile()` 的訂單範例 |
| [`examples/on_demand_skills/`](../src/agent_hook_framework/examples/on_demand_skills) | 技能按需載入的範例 |
| [`examples/`](../src/agent_hook_framework/examples) 其他檔案 | 第一階段的實驗 Workflow、Worker 與 Hook |
| [`examples/order_skills/`](../examples/order_skills) | 可安裝的技能套件範例 |
| [`main.py`](../main.py) | 本機 Deep Agents 示範，不需要 Docker |
| [`tests/`](../tests) | 測試 |

## 執行測試

在專案根目錄執行。模型都是測試替身，不需要 API key。

**完整測試**，需要 Docker：

```sh
docker compose up -d
uv sync --locked --extra runtime --extra deepagents --extra temporal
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
| Deep Agents adapter | `test_deepagents_adapter`、`test_middleware_compatibility`、`test_history_repair`、`test_session_memory` |
| 本機 Deep Agents | `test_local_agent` |
| 六項能力的移植，見[盤點](portability-inventory.md)；任務識別 | `test_portability`、`test_portability_runtime` |
| wrap middleware 封裝，見[實驗結果](wrap-experiment.md) | `test_wrap_runtime` |
| 實驗 Worker | `test_temporal_integration` |

`test_agent_runtime`、`test_skills_runtime`、`test_portability_runtime` 與 `test_wrap_runtime` 需要先啟動服務並載入 `dev.env`。

## 本機 Deep Agents 示範

`main.py` 以本機回聲模型跑一次 Deep Agents 呼叫，印出由 `after_model` 加上標記的回應。

```sh
uv sync --locked --extra deepagents
uv run --no-sync python main.py --prompt '驗證 Hook 入口'
```

## 版本

套件版本以 [`pyproject.toml`](../pyproject.toml) 與 [`uv.lock`](../uv.lock) 為準，本機服務版本以 [`compose.yaml`](../compose.yaml) 為準。

Deep Agents adapter 使用 0.7.53 的內部函式，註冊時會檢查版本。升級 Deep Agents 前，先重跑 Deep Agents adapter 的測試，確認結果仍與原生 middleware 相同。
