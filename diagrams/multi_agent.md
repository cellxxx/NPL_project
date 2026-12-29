# UML: диаграмма последовательности AcademicCheck

```mermaid
sequenceDiagram
    actor Student as Студент
    participant UI as Streamlit
    participant P as DocumentParser
    participant O as AuditOrchestrator
    participant C as ContentAgent
    participant G as Shared LLM
    participant N as ComplianceAgent
    participant T as ComplianceTools

    Student->>UI: Отчёт, задание, методичка
    UI->>P: load_document(files)
    P-->>UI: Document[] (текст и свойства)
    UI->>O: run_audit(AuditContext)
    O->>C: run_content(context)
    C->>G: Извлечь атомарные задачи
    G-->>C: Extraction
    loop До завершения или лимита шагов
        C->>C: Поиск / чтение разделов
        C->>G: Выбрать действие по наблюдениям
        G-->>C: DecisionBatch
        C->>C: Проверить ссылки, сформировать Finding
    end
    C-->>O: AgentResult (даже при частичном отказе)
    O->>N: run_compliance(context)
    opt LLM включена и доступна
        N->>G: Извлечь формальные правила
        G-->>N: JSON requirements
    end
    N->>N: Извлечение regex, применимость, планирование
    loop Пока есть проверки и остались шаги
        opt Несколько допустимых инструментов
            N->>G: Выбрать следующий инструмент
            G-->>N: tool + reason
        end
        N->>T: Измерить свойства / найти структуру / конфликт
        T-->>N: Finding[]
    end
    N-->>O: AgentResult
    O-->>UI: AuditResult (оба результата, время)
    UI-->>Student: Замечания, источники, trace, JSON
```

Графы агентов не обмениваются находками между собой. Система координирует два независимых специализированных процесса через общий контекст и объединяет их результаты. Схема соответствует интегрированной реализации.
