# Stress benchmark

Сравнение эвристик на 17 выполнимых синтетических стресс-кейсах. Пять заведомо невозможных кейсов доступны отдельно как диагностика.

## Запуск

```bash
python stress.py BASE04 /path/to/04_solution.py BASE05 /path/to/05_solution.py
```

Скрипт принимает любое количество пар `ID PATH`. Например:

```bash
python stress.py BASE04 ./04_solution.py CLDX ./cldx_solution.py
```

По умолчанию прогоняются все 17 выполнимых тестов с seed `41000`, внешний лимит — `11.5` секунды на один solver/case/seed. В `results/` создаются два файла:

- `stress_BASE04_CLDX.md` — читаемый сравнительный отчёт;
- `stress_BASE04_CLDX.json` — сырые результаты каждого запуска и агрегированные метрики.

Если файлы с такими именами уже существуют, новый отчёт получает временную метку, старый не перезаписывается.

## Опции

```bash
python stress.py --help
python stress.py --list
python stress.py --selfcheck
python stress.py --quick BASE04 ./04_solution.py CLDX ./cldx_solution.py
python stress.py --seeds 41000 41001 41002 BASE04 ./04_solution.py CLDX ./cldx_solution.py
python stress.py --include-infeasible BASE04 ./04_solution.py CLDX ./cldx_solution.py
python stress.py --case 01_cpu_saturation 07_replica_zone_saturation BASE04 ./04_solution.py CLDX ./cldx_solution.py
```

`Valid rate` — основная метрика устойчивости. Стоимость учитывается только для размещений, принятых независимым валидатором. Показатель `Mean case ratio` сравнивает среднюю стоимость по каждому кейсу с лучшим результатом среди solver-файлов, включённых в текущий запуск. Это не оценка скрытого судьи.

В `datasets/manifest.json` находятся описание кейсов и сертификаты, а `datasets/witnesses.json` содержит известное допустимое размещение для каждого положительного кейса. Их можно проверить командой `python stress.py --selfcheck`.
