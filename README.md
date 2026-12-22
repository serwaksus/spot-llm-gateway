# Spot GPU LLM Gateway (`v6.9.0`): ~115 tok/s на Blackwell за $0.67/ч

[![M8ven Publisher](https://m8ven.ai/badge/mcp/serwaksus-spot-llm-gateway-vvu84e?v=5400d913669af83b236f94811c664523&variant=verified)](https://m8ven.ai/mcp/serwaksus-spot-llm-gateway-vvu84e?s=readme)

> **Инженерный кейс и production-стек:** управляющий шлюз (`e2-micro`, $0/мес в простое) + Spot GPU оркестратор + DirectPath gRPC загрузчик весов (**2.37 GiB/s в среднем**, пик **8.04 GiB/s**) + Zero-Amnesia / Coding Harness + 18 локальных CPU MCP-инструментов для запуска 384-экспертных MoE-моделей (`DeepSeek-V4.1-Flash-1214` + `DSpark-32`) на половинном Blackwell (`$0.6696/ч` активной работы, `$0/ч` в простое, бюджет **≤ $100/мес**).

---

## Главный прорыв: Fractional Blackwell (`g4-standard-24`) + Basalt v0.8.0 + DSpark-32

При живом тестировании (`2026-12-18`) связка **`Basalt v0.8.0` + `Mix-128G.basalt` + in-place `DSpark-32` (`2.41 GiB`)** на половинном Blackwell (`g4-standard-24`: `46.7 GiB` MIG VRAM + `86.4 GiB` DDR5) оказалась одновременно **на 42.5% дешевле в час** и **существенно быстрее** полного `g4-standard-48` на `llama.cpp`:

| Метрика | Прод на `g4-standard-48` (`llama.cpp` + GPU MoE LRU) | **Прорыв на `g4-standard-24` (`Basalt v0.8.0` + `DSpark-32`)** | Эффект |
|---|---:|---:|---:|
| **Цена Spot (`us-west1` / `us-east1`)** | `$1.1648/ч` | **`$0.6696/ч`** | **`−42.5%` в час** |
| **Размещение весов (все 384 эксперта)** | `68 GiB` GPU + `55 GiB` RAM | **`33.9 GiB` GPU + `74.4 GiB` pinned DDR5 (`0%` SSD spill)** | `212K` FP8 KV = `0.2 GiB` |
| **Скорость генерации (`decode`)** | `81.7–92.9 tok/s` | **`103.8–136.6 tok/s`** *(медиана **~115 tok/s**, `hit=91.8–95.5%`, `acc=77–87%`)* | **`+30%` быстрее** |
| **Скорость чтения (`15K` prefill)** | `671.6 tok/s` | **`3,303–3,447 tok/s`** *(15 046 токенов за `4.4 с`)* | **`5.1×` быстрее** |
| **Цена за 1 000 токенов ответа** | `$0.0037` | **`$0.0016`** | **в `2.3×` дешевле** |
| **Рабочих часов GPU в `$100/мес`** | `~80 ч/мес` | **`~140 ч/мес`** *(полный рабочий месяц 8ч×5д)* | **`+75%` времени** |
| **Простой (Lock-Screen Auto-Sleep)** | `$0.00/ч` | **`$0.00/ч`** | мгновенный сон по `Win+L` / `Cmd+Ctrl+Q` |

*(Подробный разбор замеров, почему `llama.cpp` упирался в `21–25 tok/s` на `g4-standard-24`, а `Basalt` снял узкое место, а также решённые тупики — в [BENCHMARKS.md](./BENCHMARKS.md).)*

---

## Безопасность MCP и проверка кода

- Все 31 инструмента трёх MCP-серверов публикуют явные boolean-аннотации `readOnlyHint`, `destructiveHint`, `idempotentHint` и `openWorldHint`. Это подсказки для клиента, а не реализация контроля доступа: команды, правки файлов и действия UI по-прежнему требуют доверенного окружения.
- `QWEN_API_KEY` предназначен только для собственного шлюза оператора. Настройте `QWEN_GATEWAY_URL` (или `QWEN_BASE_URL` для Windows CU) на его HTTPS-адрес. Python-клиенты не отправляют ключ на HTTP, адрес-заглушку или перенаправления. CLI не использует настройки `.curlrc` и не следует редиректам.
- Golden benchmark выполняет сгенерированный Python только в отдельном контейнере без сети, с read-only rootfs, без host volumes и с лимитами ресурсов. Он не запускает код на хосте при отсутствии Docker. Перед живым бенчмарком загрузите доверенный образ `python:3.12-slim` в Docker; автоматической загрузки образа нет. Это касается именно бенчмарка, не является гарантией полной изоляции остальных инструментов.
- Офлайн-тесты контрактов и обработчиков: `python3 -m unittest -q test_mcp_security test_gateway_v55`. Windows-UI и запросы к шлюзу в новых тестах используют синтетические данные и заглушки; они не запускают GPU.

---

## Архитектура системы

```mermaid
flowchart LR
    C["IDE / CLI / Coding Agents"] --> GW["Control-Plane Gateway (e2-micro, $0/mo)\nwake_proxy_v5.py (v6.9.0)"]

    subgraph P1["CPU MCP Plane (0 GPU wake)"]
        MCP["18 CPU Tools (/mcp)\ndiff_audit · json_toml_query\ncalc_verify · pinpoint_error · validate_syntax"]
    end

    subgraph P2["Quality & Zero-Amnesia Harness"]
        QH["5-Slot SQLite MLA KV Ring\n/compact 98%+ KV Parity\nPHOTON-L2 · Pre-Commit Guard v4\nAST Prompt Auto-Tester · Loop Guard"]
    end

    subgraph P3["Spot GPU Worker Plane ($0.67/hr active · $0/hr idle)"]
        ORCH["Wake-on-Demand & <2s Failover\ncatch_cheap_spot.py\nLock-Screen Sleep (macOS Swift + Win PS1)"]
        PULL["gcs-fast-pull v3 (Go gRPC DirectPath)\n241.55 GiB in 102s (2.37 GiB/s avg, 8.04 GiB/s peak)"]
        GPU1["Primary Spot Node\nBlackwell MIG / 96GB ($0.67–$1.16/hr)"]
        GPU2["Auto-Failover Spot Node\nCross-region hot standby (<2s switch)"]
        ORCH --> GPU1
        ORCH --> GPU2
        PULL --> GPU1
    end

    GW --> MCP
    GW --> QH
    QH --> ORCH
```

---

## Ключевые инженерные подсистемы

### 1. Control-Plane Gateway & Spot Orchestrator (`wake_proxy_v5.py`, `deploy/catch_cheap_spot.py`)
- **Wake-on-Demand + `<2s` cross-region failover:** проксирует OpenAI-совместимый `/v1/chat/completions`, поднимает остановленную Spot VM по первому запросу и мгновенно переключается на резервную ноду при Spot stockout.
- **Автономный охотник за дешёвым Spot (`deploy/catch_cheap_spot.py`):** фоново мониторит зоны с минимальным тарифом, сидирует региональный бакет и проверяет готовность по GCE metadata (`seed-status=SEED_OK`) даже при compute-only OAuth scope.
- **Мгновенный сон при блокировке экрана (`POST /sleep?only_if_idle=1`):** нативные клиенты для macOS ([mac_lock_watcher.swift](./deploy/mac_lock_watcher.swift)) и Windows ([install_win_lock_sleep.ps1](./deploy/install_win_lock_sleep.ps1)) усыпляют GPU в секунду нажатия `Cmd+Ctrl+Q` / `Win+L`, если нет активного запроса.

### 2. `gcs-fast-pull v3` — DirectPath gRPC загрузчик весов (`deploy/gcs-fast-pull/main.go`)
- Написан на Go с пулом `pool=16` gRPC DirectPath соединений, `64` воркерами и тюнингом `vm.dirty_ratio`.
- Живой результат на `NVMe RAID0`: полная выкачка **`241.55 GiB` за `102.0 с`** — **`2.37 GiB/s` в среднем** (пиковая скорость в отдельном интервале **`8.04 GiB/s` / `69 Gbps`**, `3869/3869` чанков, **−70 сек** на каждый холодный старт).

### 3. Zero-Amnesia, 5-Slot SQLite MLA KV Ring & `/compact` 98%+ KV Parity
- **Ограниченное 5-слотовое LRU-кольцо в SQLite (`ds41_ring_0..4.bin`):** автоматически сохраняет (`~50 мс`) и восстанавливает (`~20 мс`) до 5 параллельных вкладок IDE без риска `ENOSPC` (`X-Qwen-KV-Hit: 77.8%`).
- **`/compact` с сохранением префикса:** после сжатия контекста переключает активный слот и воспроизводит идентичный префикс Turn-1 Auto-RAG + системного якоря, убирая полный сброс 160K KV-кэша.

### 4. Coding Harness (`PHOTON-L2`, Pre-Commit Guard v4, `18` `$0` Cloud MCP Tools)
- **`PHOTON-L2`:** добавляет KV-инвариантные указатели `file:line` к выводам упавших тестов/линтеров (0 ложных срабатываний на `read_file`/`grep`).
- **Pre-Commit Guard v4:** AST-проверка частичных правок `.py` (`_check_partial_python_edit_syntax`), валидация `.toml` (`tomllib`), блокировка git merge-конфликтов, проверка inline `python3 -c`, санитайзер служебных токенов и авто-сборщик устойчивых правил пользователя с очисткой секретов.
- **AST Prompt-Example Auto-Tester:** извлекает и проверяет буквальные примеры из промпта в 20-мс CPU-песочнице.
- **18 бесплатных MCP-инструментов (`/mcp`, 0 пробуждений GPU):** `diff_audit` (AST-дифф символов + stub/conflict/syntax/`ruff`), `json_toml_query`, `calc_verify`, `pinpoint_error`, `validate_syntax` и др.
- **Верифицированное качество:** **`16/16 (100.0%)`** на собственном сложном бенчмарке [harness2/golden_bench.py](./harness2/golden_bench.py) и **`44/44 PASS`** на юнит-тестах шлюза.

---

## Структура репозитория

```text
.
├── wake_proxy_v5.py                 # Spot GPU Gateway v6.9.0, Zero-Amnesia, PHOTON-L2, Guard v4, 18 CPU MCP tools
├── test_gateway_v55.py              # 44 unit & integration tests (0 ResourceWarnings)
├── qwen-ctl.sh                      # CLI управления шлюзом, диагностикой, сном и метриками
├── BENCHMARKS.md                    # Подробные замеры Basalt v0.8.0, DirectPath gRPC и инженерные уроки
├── .env.example                     # Шаблон переменных окружения (без реальных ключей и IP)
├── harness2/
│   ├── golden_bench.py              # 18-задачный golden benchmark (код, AST, финансовые/налоговые мосты, tool-use)
│   └── meta_optimizer.py            # Офлайн-анализатор прогонов и деградаций
└── deploy/
    ├── gcs-fast-pull/               # Go DirectPath gRPC puller (2.37 GiB/s avg, 8.04 GiB/s peak)
    ├── catch_cheap_spot.py          # Автономный охотник за дешёвыми Spot GPU
    ├── ds41_boot_start.sh           # Скрипт холодного старта GPU-ноды + KV ring
    ├── ds41_args.env                # Профиль параметров запуска inference-сервера
    ├── build_llama_v660.sh          # Сборка llama.cpp под CUDA 13.5 sm_120a + AVX-512
    ├── mac_lock_watcher.swift       # Нативный агент сна GPU при блокировке macOS
    └── install_win_lock_sleep.ps1   # Планировщик мгновенного сна GPU по Win+L на Windows
└── windows_cu/
    ├── super_harness_mcp.py         # MCP-харнес (AST/ruff/worktree security)
    ├── win_driver.py                # Безопасный Windows Computer-Use драйвер
    ├── qwen_win_cu.py               # Мультимониторный Windows CU агент + Safety Gate
    └── win_cu_mcp.py                # MCP-обёртка для Windows автоматизации
```

---

## Быстрая проверка локально

```bash
# 1. Полный прогон 44 юнит-тестов шлюза и оркестратора (без GPU и облачных ключей)
python3 -W default test_gateway_v55.py

# 2. Проверка синтаксиса всех Python-модулей
python3 -m py_compile wake_proxy_v5.py test_gateway_v55.py harness2/golden_bench.py harness2/meta_optimizer.py deploy/catch_cheap_spot.py
```

Для развёртывания скопируйте `.env.example` в `.env` и заполните свои `GCP_PROJECT`, `QWEN_API_KEY`, региональные бакеты и адреса узлов. Все реальные ключи, IP-адреса и проектные идентификаторы полностью исключены из репозитория.

## Лицензия

[MIT](./LICENSE)
