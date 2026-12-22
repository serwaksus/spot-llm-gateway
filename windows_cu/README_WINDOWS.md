# Qwen4 + Ornith-122B Windows Super-Harness & Computer Use 2.0 (`%USERPROFILE%\qwen-cu`)

Полный локальный пакет под Windows 10/11 (строго **без прав администратора** и без `csc.exe` под Kaspersky KES) для двухъярусного кластера **Qwen Gateway v5.9.0 (Harness²)**:
- **Tier-1 L4**: дообученная `Qwen4-35B-A3B` (`SFT v3 + CPO-SimPO`, `208K`, `DFlash2` ~88 tok/s, GPU Vision `2.3s`).
- **Tier-2 A100 80GB (`qwen-titan` / `qwen-apex`)**: `Ornith-1.5-122B` Uncensored (`AD-IQ4_XS_S` + GPU Vision + `DFlash2`, `208K`, ~80 tok/s, автосон 10 мин).

## Что внутри `windows_cu/`
1. **`super_harness_mcp.py`** — локальный Super-Harness MCP для `zcode` и `OpenCode` (голый stdlib + опционально `ruff`):
   - `repo_map` — PageRank-карта всех модулей/классов/функций проекта (~1.5K токенов за 1 вызов).
   - `safe_edit_file` — точный/fuzzy патч с анти-заглушкой, мгновенной проверкой AST/`ruff`/JSON/YAML и автооткатом при ошибке.
   - `run_utf8_cmd` — принудительный UTF-8 через PowerShell `-EncodedCommand` (0 багов экранирования кавычек и CP1251).
   - `verify_gate` — автодетектор `pytest`/`unittest`/`npm`/`cargo` (`GREEN`/`RED`).
   - `worktree_best_of_n` — параллельные попытки в изолированных `git worktree` с возвратом только зелёного диффа.
2. **`win_cu_mcp.py` + `win_driver.py` + `qwen_win_cu.py`** — Windows Computer Use 2.0 (Set-of-Mark UIA + **250мс пост-клик визуальная верификация `VERIFIED_CHANGE` / `NO_VISUAL_CHANGE`**).
3. **`qwen_agent_cli.py`** — автономный CLI-инженер с обязательным Verification Gate (`Done = verify_gate GREEN`):
   ```powershell
   $env:QWEN_API_KEY = "<YOUR_QWEN_API_KEY>"
   python "$env:USERPROFILE\qwen-cu\windows_cu\qwen_agent_cli.py" "Исправь баг и добавь тесты" --repo . --verify "pytest -q" --model qwen-apex
   ```
4. **`opencode.json`** — готовый конфиг для `OpenCode` на Windows (подключены `qwen-apex`, `qwen-titan`, `qwen4-35b-*` и все 3 MCP-сервера).

Перед использованием задайте HTTPS-адрес своего шлюза в `QWEN_GATEWAY_URL`, а для CU — `QWEN_BASE_URL` (с `/v1`). Не копируйте реальные ключи в конфиги Git; включайте в локальный пакет `gateway_http.py`. Перенаправления запросов с ключом не поддерживаются.

## Быстрая установка (1 минута)
```powershell
python -m venv "$env:USERPROFILE\qwen-cu\.venv"
& "$env:USERPROFILE\qwen-cu\.venv\Scripts\pip.exe" install pillow uiautomation mss playwright ruff
```
Подробная авто-инструкция подключения к `zcode` — в файле `ZCODE_WINDOWS_SETUP_FOR_GLM.md`.
