# QUBO на практике

- [Отправленные решения](./base/)
- [Помойка реализаций](./vibe/)
- [Открытые датасеты](./cloud/)
- [Стресс-тесты](./stress/)

Тесты на сравнения на открытых датасетах (результат [`results/`](./results/))

```bash
scripts/test_solver.py --n 8 --m 4 --seed-start 41000 BASE05 base/05_solution.py BASE05-all vibe/solution_gpt_05_all.py
```

Стресс-тесты на робастность (результат [`stress/results/`](./stress/results/))

```bash
stress/stress.py BASE05 base/05_solution.py BASE05-all vibe/solution_gpt_05_all.py
```

## Задача

Команда частного облака размещает взаимосвязанные сервисы на физических узлах. Она платит за активные узлы и обмен данными между ними. Реплики нужно разводить по зонам отказа, чтобы отказ одной зоны не остановил все копии.

Входные данные

| Вход                   | назначение                                                                                                                                   |
| ---------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| `nodes`                | Узлы с ID, зоной zone, пределами cpu и ram и фиксированной стоимостью включения `activation_cost`.                                           |
| `services`             | Сервисы с ID, потребностями cpu и ram, списком `allowed_nodes` и группой реплик `replica_group`. Значение `null` означает отсутствие группы. |
| `flows`                | Направленные потоки от ID from к ID to с объёмом `volume`. Каждая запись учитывается отдельно.                                               |
| `same/cross_zone_rate` | Стоимость единицы потока между разными узлами в одной зоне и между разными зонами соответственно.                                            |

Допустимое размещение

- Каждый сервис размещён ровно на одном узле из своего списка `allowed_nodes`.
- Сумма запросов к CPU и сумма запросов к RAM на каждом узле укладываются в соответствующие пределы узла.
- В каждой зоне размещена максимум одна реплика каждой группы.

Стоимость

Минимизируйте сумму activation_cost всех использованных узлов и стоимость всех потоков. За узел платят один раз, если на нём есть хотя бы один сервис. Внутри узла передача бесплатна. Между разными узлами объём потока умножается на тариф для соответствующей пары зон.

Формат ответа

Выведите объект placement с одним ID узла для каждого ID сервиса.

## Математическая модель

Определим бинарные переменные (для модели QUBO)

$$
x_{s,n} =
\begin{cases}
1, & \text{если сервис } s \text{ размещён на ноде } n,\\
0, & \text{иначе.}
\end{cases}
$$

Все переменные $x_{s,n}$ бинарные. Переменные для пар $(s,n)$, где $n\not\in \text{allowed}(s)$, не создаём. Поэтому ниже $A(s)=\text{allowed}(s)$ — множество нод, для которых переменная $x_{s,n}$ существует.

Также заметим, что на ноды $\not\in$ `allowed_nodes` мы точно не можем разместить сервис, поэтому там всегда X (константный 0)

| \*\* | N0  | N1  | N3  | N4  | N5  | N6  |
| ---- | --- | --- | --- | --- | --- | --- |
| S0   | X   |     |     |     | X   | X   |
| S1   | X   | X   | X   |     |     |     |
| S2   | X   | X   | X   |     |     |     |
| S3   | X   |     |     | X   |     | X   |
| S4   |     | X   | X   |     |     | X   |
| S5   |     | X   |     |     | X   | X   |
| S6   |     |     |     | X   | X   |     |
| S7   |     |     |     | X   |     |     |

### Ограничение: одна нода для сервиса

Тогда ограничение: одна нода для сервиса

$\sum_{n\in \text{allowed}(s)} x_{s,n} = 1$

Возможный штраф для этого условия квадратичный

$P \cdot \left( (\sum_{n\in \text{allowed}(s)} x_{s,n})  - 1\right)^2$

$E_{\text{assign}} = P_{\text{assign}}\sum_{s\in S}\left(\sum_{n\in A(s)}x_{s,n}-1\right)^2$

Для каждого $s$ выражение внутри скобок равно нулю тогда и только тогда, когда ровно одна из его допустимых переменных равна 1.

$P_{\text{assign}}$ **должен быть достаточно большим**, чтобы выигрыш по остальным слагаемым не делал выгодным решение, в котором сервис не назначен или назначен нескольким нодам.

### Стоимость: активация нод

$y_n\in\{0,1\}$ — отдельная бинарная переменная QUBO, обозначающая состояние ноды:

- $y_n=1$ — нода включена;
- $y_n=0$ — нода выключена.

Желаемый смысл переменной: нода включена тогда, когда на ней размещён хотя бы один сервис. То есть в допустимом размещении должно выполняться $y_n=1$ тогда и только тогда, когда $\sum_s x_{s,n}>0$.

В текущей QUBO-модели $y_n$ — самостоятельная переменная, а согласованность с $x$ задаётся энергетическими слагаемыми ниже; мы не подставляем булеву функцию от $x$ напрямую.

Тогда в общей стоимости

$E_{\text{activation}}=\sum_n \text{activation}_n\cdot y_n$

### Ограничение: сервис на мертвой ноде

Для каждой допустимой пары $(s,n)$ рассмотрим четыре сочетания:

- $x_{s,n}=0,\ y_n=0$ — сервис не на этой ноде, нода выключена: согласованно.
- $x_{s,n}=1,\ y_n=1$ — сервис размещён на включённой ноде: согласованно.
- $x_{s,n}=0,\ y_n=1$ — этот сервис не на ноде, но нода может быть включена из-за другого сервиса: согласованно.
- $x_{s,n}=1,\ y_n=0$ — сервис размещён на выключенной ноде: несогласованно.

Последний случай штрафуем квадратичным выражением $P_{\text{link},n}x_{s,n}(1-y_n)$.

$E_{\text{link}}=\sum_{n\in N}P_{\text{link},n}\sum_{s:\,n\in A(s)}x_{s,n}(1-y_n)$

Коэффициент делаем поузловым. При неотрицательной стоимости активации достаточно потребовать

$P_{\text{link},n}>\text{activation}_n$

Почему: если на ноде есть хотя бы один назначенный сервис, переход $y_n:0\to1$ убирает штраф как минимум $P_{\text{link},n}$, а добавляет стоимость активации $\text{activation}_n$. Поэтому для такого занятого узла энергетически выгодно выбрать $y_n=1$. Если стоимость активации строго положительна, пустой узел, наоборот, предпочитает $y_n=0$.

При нулевой стоимости активации у пустого узла возможна безразличность между $y_n=0$ и $y_n=1$; на стоимость размещения это не влияет. Это энергетическое согласование переменных, а не жёсткое равенство для каждого произвольного битового состояния.

### Ограничение: CPU и RAM

$\sum_s cpu_s x_{sn} \le CPU_n$

$\sum_s ram_s x_{sn} \le RAM_n$

- Когда требующиеся ресурсы _превышают_ допустимую - это всегда плохо.
- Когда требующиеся ресурсы _сильно ниже_ допустимого - можем ещё добавить?

Возможные штрафы для этого условия

1. Стремимся загрузить CPU на 100%: $P \cdot \left(\sum_s cpu_s x_{sn} - CPU_n\right)^2$ (_может быть избыточным_)
2. Превышение и малое исполльзование лимита: $P_1 \cdot \left(\sum_s cpu_s x_{sn} > CPU_n\right) + P_2 \cdot \left(\sum_s cpu_s x_{sn} \le CPU_n\right)$ (_добавляет ненужный штраф допустимым решениям_)
3. Превышение лимита: $P \cdot \left(\sum_s cpu_s x_{sn} > CPU_n\right)$ (_индикатор, не функция бинарных переменных_)

Не густо, просим помощи SI, предложение: разложение индикатора превышения (пункт 3) на бинарные переменные

Введём переменную свободных ресурсов: $slack=CPU_n-load$

Введём двоичные переменные $u_k$, которые кодируют остаток ресурсов: $slack_n=\sum_k 2^k u_k$

Получаем равенство (вместо индикатора превышения): $\sum_s cpu_sx_{sn}+slack_n=CPU_n$

$E_{\text{CPU}}= P \cdot \left(\sum_s cpu_sx_{sn}+\sum_k2^ku_k-CPU_n\right)^2$

> Ресерч говорит о перегрузке из-за slack!

$E_{CPU}=P_{CPU}\sum_n
\left(
\sum_s cpu_sx_{sn}+
\sum_k2^ku_{nk}^{CPU}-CPU_n
\right)^2$

$E_{RAM}=P_{RAM}\sum_n
\left(
\sum_s ram_sx_{sn}+
\sum_k2^ku_{nk}^{RAM}-RAM_n
\right)^2$

### Ограничение: распределенность нод группы реплик по зонам

Для каждой пары сервисов $i<j$ с одинаковой ненулевой группой реплик $g(i)=g(j)\ne\text{None}$ проверяем выбранные ими ноды. Недопустима ситуация, когда обе реплики попали в одну зону, даже если сами ноды разные.

Переменные существуют только для разрешённых сервису нод, поэтому в сумме нужно явно перебирать $n\in A(i)$ и $m\in A(j)$.

Тогда штраф за нарушение ограничения:

$E_{\text{replicas}} = P_{\text{rep}}
\sum_{\substack{i<j\\g(i)=g(j)\\g(i)\ne\text{None}}}
\sum_{\substack{n\in A(i),\ m\in A(j)\\\text{zone}(n)=\text{zone}(m)}}
x_{i,n}x_{j,m}$

Каждая пара сервисов одной группы учитывается один раз (за счёт $i<j$). Если в одной зоне окажутся три реплики, штраф сработает для каждой из трёх пар.

### Стоимость: обмен данными

При взаимодействии сервисов в двух точках

$x_{i,n} \cdot x_{j,m} = 1$, где ${i,j}\in S, {n,m}\in N$

По нодам можно вычислить стоимость взаимодействия

$r(n,m)=\begin{cases}
0, & n=m,\\
\text{same\_zone\_rate}, & n\ne m,\ \text{zone}(n)=\text{zone}(m),\\
\text{cross\_zone\_rate}, & \text{zone}(n)\ne \text{zone}(m).
\end{cases}$

Перебирая все ноды получаем общую стоимость взаимодействий

$E_\text{flows} = \sum_{i,j} \text{volume}(i, j) \cdot \sum_{n, m} r(n,m) \cdot x_{i,n} \cdot x_{j,m}$

$E_{\text{flows}} = \sum_{(i,j)\in\text{flows}} \text{volume}(i,j)\cdot
\sum_{n\in A(i)}\sum_{m\in A(j)}
r(n,m)\cdot x_{i,n}x_{j,m}$

Суммируем непосредственно по исходным записям `flows`, без предварительной агрегации. Каждая запись учитывается один раз; если во входе отдельно присутствуют $(i,j)$ и $(j,i)$, обе записи остаются в сумме.

### Итоговая формула

$E =
E_{\text{assign}}+
E_{\text{activation}}+
E_{\text{link}}+
E_{\text{CPU}}+
E_{\text{RAM}}+
E_{\text{replicas}}+
E_{\text{flows}}$

## Развёрнутая QUBO-модель

Необходимо привести энергию модели к стандартному виду:

$E(z)=C+\sum_i Q_{ii}z_i+\sum_{i<j}Q_{ij}z_iz_j$

Где:

- $z_i \in \{0,1\}$ — все перенумерованные бинарные переменные ($x, y, u$);
- $Q_{ii}$ — линейные коэффициенты;
- $Q_{ij}$ — квадратичные коэффициенты;
- $C$ — константа.

> Делегируем приведение на SI

Обозначим $z_i$ — все бинарные переменные модели, а $w_i$ — их веса в ограничениях CPU/RAM.

$$E_{assign} = \underbrace{P_{assign}|S|}_{C} - \underbrace{P_{assign}\sum_s\sum_{n\in A_s}x_{sn}}_{\text{линейные}} + \underbrace{2P_{assign}\sum_s\sum_{n\in A_s,\,m\in A_s,\,n<m}x_{sn}x_{sm}}_{\text{квадратичные}}$$

$$E_{activation} = \underbrace{0}_{C} + \underbrace{\sum_n \text{activation}_n\,y_n}_{\text{линейные}} + \underbrace{0}_{\text{квадратичные}}$$

$$E_{link} = \underbrace{0}_{C} + \underbrace{\sum_n\sum_{s:n\in A_s}P_{link,n}x_{sn}}_{\text{линейные}} - \underbrace{\sum_n\sum_{s:n\in A_s}P_{link,n}x_{sn}y_n}_{\text{квадратичные}}$$

$$E_{CPU} = \underbrace{P_{CPU}\sum_n CPU_n^2}_{C} + \underbrace{P_{CPU}\sum_n\sum_i(w_i^2-2CPU_nw_i)z_i}_{\text{линейные}} + \underbrace{2P_{CPU}\sum_n\sum_{i<j}w_iw_jz_iz_j}_{\text{квадратичные}}$$

Здесь $z_i$ и $w_i$ — переменные и их веса для CPU конкретного узла: $x_{sn}$ с весом $cpu_s$ или slack-переменные с весами $2^k$.

$$E_{RAM} = \underbrace{P_{RAM}\sum_n RAM_n^2}_{C} + \underbrace{P_{RAM}\sum_n\sum_i(w_i^2-2RAM_nw_i)z_i}_{\text{линейные}} + \underbrace{2P_{RAM}\sum_n\sum_{i<j}w_iw_jz_iz_j}_{\text{квадратичные}}$$

Здесь $z_i$ и $w_i$ — переменные и их веса для RAM конкретного узла: $x_{sn}$ с весом $ram_s$ или slack-переменные с весами $2^k$.

$$E_{replica} = \underbrace{0}_{C} + \underbrace{0}_{\text{линейные}} + \underbrace{P_{rep}\sum_{i<j,\,group(i)=group(j)\ne None}\sum_{n\in A_i,\,m\in A_j,\,zone(n)=zone(m)}x_{in}x_{jm}}_{\text{квадратичные}}$$

$$E_{flow} = \underbrace{0}_{C} + \underbrace{0}_{\text{линейные}} + \underbrace{\sum_{(i,j)\in F}volume_{ij}\sum_{n\in A_i,\,m\in A_j}r(n,m)x_{in}x_{jm}}_{\text{квадратичные}}$$

**Итого:** все эти выражения уже записаны в форме QUBO. При сборке итоговой модели одинаковые линейные и квадратичные коэффициенты нужно складывать.

| Слагаемое        | Константа              | Линейные коэффициенты              | Квадратичные коэффициенты                 |
| ---------------- | ---------------------- | ---------------------------------- | ----------------------------------------- |
| $E_{assign}$     | $P_{assign}\|S\|$      | $-P_{assign}$ для каждого $x_{sn}$ | $+2P_{assign}$ для пар размещения сервиса |
| $E_{activation}$ | 0                      | $+\text{activation}_n$ для $y_n$   | 0                                         |
| $E_{link}$       | 0                      | $+P_{link,n}$ для $x_{sn}$         | $-P_{link,n}$ для $x_{sn}y_n$             |
| $E_{CPU}$        | $P_{CPU}\sum_nCPU_n^2$ | $P_{CPU}(w_i^2-2CPU_nw_i)$         | $2P_{CPU}w_iw_j$                          |
| $E_{RAM}$        | $P_{RAM}\sum_nRAM_n^2$ | $P_{RAM}(w_i^2-2RAM_nw_i)$         | $2P_{RAM}w_iw_j$                          |
| $E_{replica}$    | 0                      | 0                                  | $+P_{rep}$ для запрещённых пар            |
| $E_{flow}$       | 0                      | 0                                  | $+volume_{ij}r(n,m)$                      |

## Реализация

```mermaid
flowchart LR
    A["Распаковка\nprepare_instance"] --> B(["Масштаб и штрафы\nprepare_penalty"])
    B --> C["Жадный поиск\nprepare_initial_placement"]
    C --> D(["Сборка модели\nbuild_qubo"])
    D --> E("Инициализировать\ninit_search_state")
    E --> F("Отжиг\nannealing")

```

### Масштаб и штрафы

Оценка масштаба: максимум по стоимости активации + всем сетевым взаимодействиям (максимальный объем взаимодействия \* max(cross, same)) для одного сервиса

Для перемещения одного сервиса изменение сетевой стоимости по модулю не превышает: $maxdeg * \max{(same, cross)}$

$M_\text{scale} = \max{(activation)} + maxdeg * \max{(same, cross)}$

Возьмем базовый штраф, чтобы нарушать ограничения было невыгодно. Получаем ограничение $P_\text{base} > M_\text{scale}$. В базовый штраф добавим как минимум единицу.

Возьмем самый большой по стоимости ход: обмен двух сервисов. Получаем ограничение $P_\text{base} > 2 \cdot M_\text{scale}$.

Берем запас ещё в два раза, получаем эмперически $P_\text{base} = 4 \cdot M_\text{scale} + 1$

Штраф за нарушение

- распределенность нод группы реплик по зонам: $P_\text{replica} = P_\text{base}$
- одна нода на сервис: $P_\text{assign} = P_\text{base}$
- превышение CPU и RAM: $P_\text{CPU} = P_\text{RAM} = 2 * P_\text{base}$ (двойка делает перегруз заведомо дороже нарушения реплик)

Штрафы для ограничения размещения сервиса на мертвой ноде

$P_{\text{link},n} = \text{activation}_n + 1$

### Жадный поиск

> Целиком и полностью отдается на откуп LLM

- `BASE01`-`BASE02`: `random_noise_greedy` поиск первого доступного решения, claude sonnet
- `BASE03`+: поиск лучшего решения из 8 запусков (fallback на `random_noise_greedy`), релизация GLM, интеграция GPT

### Отжиг (`BASE01`-`BASE02`)

```mermaid
flowchart TD
    A["Выбираем случайное число r"] --> B{"r"}
    B -->|"0–0.80"| C["RELOCATION — 80%"]
    B -->|"0.80–0.95"| D["SWAP — 15%"]
    B -->|"0.95–1.00"| E["CLOSE NODE — 5%"]
    C --> F["Перемещаем один сервис"]
    D --> G["Меняем местами два сервиса"]
    E --> H["Выселяем все сервисы с узла"]
    F --> I["Расчёт ΔE"]
    G --> I
    H --> I
    I --> J{"Metropolis"}
    J -->|"Принять"| K["commit"]
    J -->|"Отклонить"| L["raw_back"]

```

### Отжиг (`BASE03`)

```mermaid
flowchart TD
    A["Выбираем r"] --> B{"Тип хода"}
    B -->|"15%"| C["FLOW MOVE"]
    B -->|"12%"| D["TARGETED SWAP"]
    B -->|"6%"| E["BEST RELOCATION"]
    B -->|"2%"| F["CLOSE NODE"]
    B -->|"0.5%"| G["OPEN NODE"]
    B -->|"64.5%"| H["RANDOM RELOCATION"]
    C --> I["Расчёт ΔE"]
    D --> I
    E --> I
    F --> I
    G --> I
    H --> I
    I --> J{"Metropolis"}
    J -->|"Принять"| K["commit"]
    J -->|"Отклонить"| L["raw_back"]

```

### Отжиг (`BASE04`)

```mermaid
flowchart TD
    A["Выбираем r"] --> B{"Тип хода"}

    B -->|"15%"| C["FLOW MOVE"]
    B -->|"12%"| D["TARGETED SWAP"]
    B -->|"6%"| E["BEST RELOCATION"]
    B -->|"2%"| F["CLOSE NODE"]
    B -->|"0.5%"| G["OPEN NODE"]
    B -->|"64.5%"| H["RANDOM RELOCATION"]

    C --> I["_reloc_dE"]
    H --> I
    D --> J["_swap_dE"]
    F --> K["Составной ход: последовательные переносы"]
    G --> K

    I --> L["Точное ΔE без изменения состояния"]
    J --> L
    K --> M["Суммарное ΔE"]

    L --> N{"Metropolis"}
    M --> N

    N -->|"Принять"| O["apply_reloc / apply_swap / фиксация"]
    N -->|"Отклонить"| P["Без изменений / raw_back для составного хода"]

    E --> Q["Оценить все разрешённые узлы одного сервиса"]
    Q --> R{"Есть ΔE < 0?"}
    R -->|"Да"| S["Применить лучший перенос"]
    R -->|"Нет"| T["Без изменений"]

    O --> U["Обновить энергию и best"]
    S --> U
    P --> V["Следующая итерация"]
    T --> V
    U --> V

```

### Отжиг (`BASE05`)

```mermaid
flowchart TD
    A["MOVE_WEIGHTS → _compile_schedule()"] --> B["_anneal_segment()"]
    B --> D{"ВЫБОР МЕТОДА"}

    subgraph MOVES["ПРЕДЛАГАЕМЫЕ ХОДЫ"]
        direction TB
        R["RANDOM RELOCATION<br/>_propose_random()"]
        F["FLOW MOVE<br/>_propose_flow()"]
        S["TARGETED SWAP<br/>_propose_swap()"]
        BR["BEST RELOCATION<br/>_propose_best()"]
        CL["CLOSE NODE<br/>_propose_close()"]
        OP["OPEN NODE<br/>_propose_open()"]
    end

    D --> R
    D --> F
    D --> S
    D --> BR
    D --> CL
    D --> OP

    R --> DE
    F --> DE
    S --> DE
    BR --> DE

    CL --> VR["_virtual_reloc()"]
    OP --> VR

    VR --> DE

    DE["_reloc_dE() / _swap_dE()<br/><br/>return (ΔE, s₁, n₁, s₂, n₂, ...)"]

    DE --> M{"METROPOLIS"}

    M -->|"Принять"| COM["_commit()<br/>_apply_reloc()<br/>E[0] += ΔE → report()"]
    M -->|"Отклонить"| REJ["БЕЗ ИЗМЕНЕНИЙ"]

    classDef blue fill:#1f3a60,stroke:#58a6ff
    classDef gray fill:#21262d,stroke:#8b949e
    classDef amber fill:#4a3514,stroke:#d29922
    classDef green fill:#13382c,stroke:#3fb950

    class A,R,F,S,BR,CL,OP blue
    class B,D,VR,DE,REJ gray
    class M amber
    class COM green

    style MOVES fill:#161b22,stroke:#58a6ff,stroke-width:1px
```

### Отжиг (`BASE06`)

```mermaid
flowchart TD
    A["MOVE_WEIGHTS → _compile_schedule()"] --> B["_anneal_segment()"]
    B --> D{"ВЫБОР МЕТОДА"}

    subgraph MOVES["ПРЕДЛАГАЕМЫЕ ХОДЫ"]
        direction TB
        R["RANDOM RELOCATION<br/>_propose_random()"]
        F["FLOW MOVE<br/>_propose_flow()"]
        S["TARGETED SWAP<br/>_propose_swap()"]
        TW["THREE-WAY<br/>_propose_three_way()"]
        BL["BLOCK<br/>_propose_block()"]
        BR["BEST RELOCATION<br/>_propose_best()"]
        CL["CLOSE NODE<br/>_propose_close()"]
        OP["OPEN NODE<br/>_propose_open()"]
        EJ["EJECTION<br/>_propose_ejection()"]
        CE["CLOSE+EJECTION<br/>_propose_close_ejection()"]
    end

    D --> R
    D --> F
    D --> S
    D --> TW
    D --> BL
    D --> BR
    D --> CL
    D --> OP
    D --> EJ
    D --> CE

    R --> DE
    F --> DE
    S --> DE
    BR --> DE

    CL --> VR["_virtual_reloc()"]
    OP --> VR
    VR --> DE

    EJ --> RC["_repair_chain()"]
    CE --> RC
    TW --> PM
    BL --> PM
    RC --> PM

    PM["_plan_move()"] --> OUT
    DE["_reloc_dE() / _swap_dE()<br/><br/>return (ΔE, s₁, n₁, s₂, n₂, ...)"] --> OUT

    OUT["Результат хода<br/>return (ΔE, s₁, n₁, s₂, n₂, ...)"]

    OUT --> M{"METROPOLIS"}

    M -->|"Принять"| COM["_commit()<br/>_apply_reloc()<br/>E[0] += ΔE → report()"]
    M -->|"Отклонить"| REJ["БЕЗ ИЗМЕНЕНИЙ"]

    classDef blue fill:#1f3a60,stroke:#58a6ff
    classDef gray fill:#21262d,stroke:#8b949e
    classDef amber fill:#4a3514,stroke:#d29922
    classDef green fill:#13382c,stroke:#3fb950

    class A,R,F,S,BR,CL,OP,TW,BL,EJ,CE blue
    class B,D,VR,DE,RC,REJ gray
    class PM,OUT green
    class M amber
    class COM green

    style MOVES fill:#161b22,stroke:#58a6ff,stroke-width:1px
```
