# HW-202 — CLI без меню та JSONL-події

## Перевірка конфігурації

Перевірити активний `config.toml`:

```sh
heretic-wave --check-config
```

Для іншого TOML-файлу використовуйте `HERETIC_CONFIG_FILE`. Перевірка
застосовує ті самі джерела налаштувань, що й запуск, включно з аргументами CLI
та змінними `HERETIC_*`:

```sh
HERETIC_CONFIG_FILE=./config.toml heretic-wave --check-config
heretic-wave --check-config --model organization/model
```

Конфігурація має містити `model` або отримати його з CLI. Команда завершується
після валідації: модель і дані не завантажуються.

## Запуск без меню

Для оптимізації, вибору найкращого trial і збереження адаптера задайте потрібні
рішення явно:

```sh
heretic-wave \
  --model organization/model \
  --n-trials 1 \
  --trial-index 0 \
  --model-action save \
  --save-directory ./output/model \
  --export-strategy adapter \
  --non-interactive \
  --event-format jsonl
```

Якщо для моделі вже існує checkpoint, додайте `--checkpoint-action continue`
або `--checkpoint-action restart`. `continue` відновлює сумісний запуск;
конфігурація та початковий бюджет мають збігатися з журналом Optuna.
`restart` видаляє попередній checkpoint і починає оптимізацію заново. Без
потрібного параметра CLI завершується кодом `2`
і поясненням, а не відкриває меню. Режим без меню приймає дію
`model_action = "save"`; для оцінювання наявної моделі використовуйте
`--evaluate-model organization/model --non-interactive`.

## Перевірка потоку подій без моделі

`--dry-run` перевіряє CLI та схему подій, не завантажуючи модель, не звертаючись
до мережі й не створюючи файлів:

```sh
heretic-wave --model example/model --dry-run --event-format jsonl
```

Кожен рядок stdout є окремим JSON-об'єктом. Усі звичайні повідомлення та
діагностика надходять у stderr. Наприклад:

```json
{"schema_version":1,"run_id":"…","event":"stage.progress","stage":"optimization","status":"running","progress":{"current":1,"total":1},"scores":{"baseline":[{"name":"example_score","value":1.0,"display":"1.00"}],"current":[{"name":"example_score","value":0.5,"display":"0.50"}]},"final_path":null,"timestamp":"…"}
```

Кожна подія має такі поля:

| Поле | Значення |
| --- | --- |
| `schema_version` | Ціле число версії схеми, наразі `1`. |
| `run_id` | UUID, однаковий для всіх подій одного процесу запуску. |
| `event` | `run.started`, `stage.started`, `stage.progress`, `stage.completed`, `stage.failed`, `run.completed`, `run.failed`, `run.interrupted`, `configuration.valid` або `configuration.failed`. |
| `stage` | Етап: `configuration`, `run`, `model_load`, `evaluation`, `optimization`, `reproduction`, `export` чи `preflight`. |
| `status` | `started`, `running`, `completed` або `failed`. |
| `progress` | `{ "current": число, "total": число }` або `null`; оптимізація повідомляє завершені й заплановані trials. |
| `scores` | `null` або об'єкт із масивами `baseline` та `current`; кожен елемент містить `name`, числовий `value` і рядок `display`. |
| `final_path` | Шлях локального експорту, ID репозиторію або `null`. У `--dry-run` це маркер `<dry-run>/modified-model`, файл не створюється. |
| `timestamp` | Час події в ISO 8601 UTC. |
| `error` | Додається лише для невдалої події; короткий опис причини. |

Стабільні коди завершення: `0` — успіх або валідний конфіг; `1` — помилка
виконання, зокрема невдалий експорт у `--non-interactive` (подія
`run.failed`); `2` — помилка аргументів/конфігурації або не задане обов'язкове
рішення без меню; `130` — переривання користувачем.
