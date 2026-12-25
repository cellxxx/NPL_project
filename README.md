# AcademicCheck

Разработка агентной системы интеллектуальной проверки соответствия студенческой отчётной документации требованиям образовательной организации.

## Цель

Предварительная проверка отчётов НИР, практики и ВКР на соответствие индивидуальному заданию и требованиям образовательной организации. Система формирует аргументированные замечания и рекомендации, а не пишет или автоматически исправляет работу.

## Архитектура

```mermaid
flowchart TD
    A["Отчёт, методичка, индивидуальное задание, замечания"] --> P["Парсеры DOCX/PDF"]
    P --> C["ContentAgent"]
    P --> N["ComplianceAgent"]
    C --> O["Оркестратор: объединение результатов"]
    N --> O
    O --> UI["Итоговый отчёт в Streamlit"]
```

- **ContentAgent** проверяет содержательное соответствие: задачи индивидуального задания, доказательства выполнения, согласованность выводов, замечания руководителя.
- **ComplianceAgent** проверяет требования методички, их применимость, структуру и форматирование.
- Каждый агент выбирает инструменты в зависимости от промежуточного результата; формальные измерения выполняются кодом.
- Оркестратор запускает две ветви, собирает результаты и обрабатывает частичные отказы.

## Распределение ответственности

| Участник 1 | Участник 2 |
|---|---|
| `agents/content_agent/` | `agents/compliance_agent/` |
| `orchestration/` | `parsers/`, `streamlit_app.py` |
| `baselines/single_shot.py`, `baselines/single_agent.py` | `baselines/rule_based.py` |
| `evaluation/content/` | `evaluation/compliance/` |

Совместно: `schemas/`, тестовые документы и их разметка, `evaluation/multi_agent/`, тестирование интеграции, UML и презентация. Изменения общего контракта предварительно согласовываем.

## Структура

```text
agents/
├── content_agent/
│   ├── graph.py
│   ├── prompts.py
│   ├── state.py
│   └── tools.py
└── compliance_agent/
    ├── graph.py
    ├── prompts.py
    ├── state.py
    └── tools.py
orchestration/
    └── graph.py
parsers/
    ├── docx_parser.py
    └── pdf_parser.py
schemas/
    └── models.py
baselines/
evaluation/
    ├── content/
    ├── compliance/
    └── multi_agent/
tests/
results/
streamlit_app.py
requirements.txt
.env.example
README.md
```

## Старт разработки

Рекомендуем Python 3.11–3.12. Из корня репозитория в PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

В `.env` указываем выбранного провайдера и модель. Ключи и реальные студенческие документы не коммитим; используем синтетические или обезличенные данные.

**Текущий статус:** начальный каркас. Общий контракт описан в `schemas/models.py`; функции агентов, парсеров и интеграции намеренно оставлены заготовками. Streamlit показывает статус разработки, а не имитацию результатов. LLM и инструменты ещё не подключены.

## Контракт интеграции

- `run_content(context: AuditContext) -> AgentResult`
- `run_compliance(context: AuditContext) -> AgentResult`
- `run_audit(context: AuditContext) -> AuditResult`

Каждому требованию присваиваем уникальный ID с префиксом `content-` или `compliance-`. Ссылка на доказательство: `doc_id`, `block_id`, необязательная точная цитата. Статусы: `satisfied`, `violated`, `unknown`, `not_applicable`. При недостатке данных используем `unknown`. При частичном выполнении явно нарушенного обязательного требования — `violated` с пояснением.

## Эксперименты

Сравниваем rule-based, single-shot LLM, один универсальный агент и два специализированных агента на одинаковых данных. Основные показатели: Precision, Recall, F1-score, точность доказательств, полнота охвата требований, корректность отказов и время работы. Все оценки получаем из фактических прогонов; документы с эталонной разметкой храним отдельно от материалов для отладки.

## Работа с Git

В `main` храним стабильную версию. Участник 1 начинает с ветки `feature/content-agent`, участник 2 — с `feature/compliance-agent`. После реализации — Pull Request в `main` и взаимное ревью.
