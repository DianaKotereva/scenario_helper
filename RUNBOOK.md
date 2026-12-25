# Runbook

## Поиск Scene20

В основном графе `app.invoke` и интерфейсе Streamlit по умолчанию включён
`SCENE20_ENABLED=true`. Агент чередует результаты полнотекстового и векторного
поиска при первом чтении до 12 блоков. После обращения к графу персонажей
он добирает до 20 разных блоков с учётом вопроса, сводок и соседних эпизодов.
Карточки персонажей и связи остаются в контексте генератора.

Для воспроизведения профиля MVP используйте `USE_FAISS=False`,
`PHASE_A_RECALL_K=20`, `GENERATOR_SCENES=false` и `LLM_TYPE=deepseek`.
Укажите в `SNAPSHOT_DIR` каталог подготовленной книги. Векторный индекс
`ES_INDEX_NAME` и индекс текстов `CHAPTERS_INDEX_NAME` должны относиться
к тому же изданию. Локальный BM25 из pickle в этом профиле не загружается.
Лексический поиск использует тексты активной книги.

В каталоге книги рядом с `chapters.jsonl` и файлами графа нужен
`chapter_summaries.jsonl` в UTF-8. Каждая строка содержит целочисленный
`chapter_id` и непустую строку `summary`, по одной на каждый блок книги.
Проверяйте наличие этого файла отдельно после экспорта новой книги.
При отсутствии, неполноте или повреждении сводок сохраняется прежний добор
из графа в пределах `MAX_CHAPTERS_IN_CONTEXT`. При недоступности графа
остаётся штатный режим чтения только текста.

Проверить фактический режим можно в результате `app.invoke` по полям
`reading_policy` (`Scene20` или `graph` при выполнении этапа добора),
`snapshot_mode`, `read_chapter_ids` и `missing_chapter_ids`.
Для возврата к прежнему профилю установите `SCENE20_ENABLED=false`
и перезапустите процесс приложения.

## Быстрый старт

1. Поднять сервисы:
```powershell
docker compose up -d --build
```

2. Инициализировать индекс OpenSearch (идемпотентно):
```powershell
docker exec -e PYTHONPATH=/app scenario_helper-frontend-1 python tools/init_db.py
```

3. Проверить, что сервисы живы:
```powershell
docker compose ps
```

4. Проверить smoke-test агента:
```powershell
docker exec -e PYTHONPATH=/app scenario_helper-frontend-1 python -c "from src.agent.agent_graph.agent_graph import app; s=app.invoke({'user_question':'Кто такой Малекит?'}); print(len(str(s.get('final_answer',''))))"
```

## Повторная инициализация индекса

- Если индекс уже заполнен, `tools/init_db.py` ничего не делает.
- Принудительная пересборка:
```powershell
docker exec -e PYTHONPATH=/app scenario_helper-frontend-1 python tools/init_db.py --force-reload
```

## Остановка

```powershell
docker compose down
```

## Debug Preprocess (до 5 глав)

```powershell
python -m tools.preprocess_book.main --book-path data/Ten-i-Plama.txt --debug
```

Полезные флаги:
- `--debug` — включает быстрый режим и ограничивает обработку максимум 5 глав.
- `--max-chapters N` — явный лимит глав; в debug режиме всё равно не больше 5.
