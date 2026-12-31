# agent-hook-framework 協作規則

這份檔案給 Codex、Claude 和其他 Agent 共用。在 WorkProjects 工作區開工時，還要讀工作區根目錄的 `AGENTS.md`，也就是正式資料夾往上兩層；從 `.worktrees/<agent>/<工作目錄>/` 開工則往上三層。

## 工作目錄與分支

- 正式資料夾維持 `main`，Agent 只讀取，不直接修改、不切換分支。唯一例外是進 `main` 的 PR 合併後，由 Claude 依工作區 `AGENTS.md` 的步驟更新。
- 每個 Agent 用自己的 worktree 和分支。在工作區內，worktree 放在 `.worktrees/<agent>/`。
- 每張母單的分支 `feature/<母單編號>-<簡述>` 由 Claude 從 `origin/main` 建立和管理。Codex 要改文件時，從母單分支另開 `codex/<母單編號>-<簡述>`，再開 PR 到母單分支，由 Claude 檢查後合併。
- 不在別人的 worktree 或分支上修改、提交或清理。Codex 和 Claude 不在同一條分支上提交。
- 只移除自己的 worktree。先確認內容已合併（只用來驗收的除外），再執行 `git status --short --ignored`，確認沒有未提交的檔案，被忽略的檔案也都不需要保留。不加 `--force`。

## 誰改哪份文件

- Codex：需求、使用情境、使用文件、`README.md`，以及母單 Issue 的範圍與驗收。
- Claude：架構文件與架構圖、開發計畫、程式、測試。
- 需要改對方負責的文件時，在 Issue 或 PR 寫明檔案、段落和建議內容，由負責的一方修改。
- Codex 額度用完時，Claude 可以代寫母單，以及必要的使用文件和 `README.md`，並註明「claude 代寫」。母單仍要專案負責人同意才開工。

<!-- dual-agent-workflow:begin v5.5.0 -->
## 雙 Agent 協作

分工與流程以 `dual-agent-workflow` skill 為準，這裡不重寫。開工、交接、開 PR、驗收，或需要專案負責人決定前，先讀公開 `main` 上的最新版並照做，它引用的檔案在同一個資料夾：
https://raw.githubusercontent.com/oachan/dual-agent-workflow/main/skill/dual-agent-workflow/SKILL.md

不能上網時，用本機安裝的 skill（通常在 `~/.agents/skills/` 或 `~/.claude/skills/`）。兩者都讀不到，才告訴專案負責人，只做唯讀的工作。這個區塊標記上的版號只供設定腳本比對，不是要讀的版本。

本專案的設定、例外與其他規範和 skill 不同時，以本專案為準；下面兩條底線除外。

底線：agent 不合併也不推 `main`；不把資料禁區寫進 GitHub。

### 本專案設定
- GitHub repo：oachan/agent-hook-framework；專案負責人：Guan
- 長期規劃文件（選填）：無
- 技術文件：docs/
- 資料禁區（不寫進 issue、PR、留言、commit）：個資、憑證、客戶資料、郵件資料、持股資料
- 只有人能做的事：push main、權限、登入、付費操作、上線

### 專案例外
- 架構與開發都由 Claude 負責（2026-12-29 專案負責人指定）。Skill 裡 Codex 的「設計」指需求、範圍與驗收情境。
- Codex 負責的文件修改照「工作目錄與分支」併入母單分支，進 `main` 仍只送一個 PR。
<!-- dual-agent-workflow:end -->
