#!/usr/bin/env python3
import dimod
import math
from collections.abc import Mapping
from numbers import Integral, Real


def require_nonnegative_integer(value, field_name):
    """Проверяет целочисленный неотрицательный ресурс без молчаливого int()-округления."""
    if isinstance(value, bool):
        raise ValueError(f"{field_name} должен быть неотрицательным целым числом")
    if isinstance(value, Integral):
        result = int(value)
    elif isinstance(value, Real) and math.isfinite(float(value)) and float(value).is_integer():
        result = int(value)
    else:
        raise ValueError(f"{field_name} должен быть целым числом; получено {value!r}")
    if result < 0:
        raise ValueError(f"{field_name} не может быть отрицательным")
    return result


def validate_resource_data(data):
    """Проверяет CPU/RAM и ссылки allowed_nodes до построения переменных."""
    node_ids = [node["id"] for node in data["nodes"]]
    if len(node_ids) != len(set(node_ids)):
        raise ValueError("ID узлов должны быть уникальными")
    service_ids = [service["id"] for service in data["services"]]
    if len(service_ids) != len(set(service_ids)):
        raise ValueError("ID сервисов должны быть уникальными")
    known_nodes = set(node_ids)
    for node in data["nodes"]:
        require_nonnegative_integer(node["cpu"], f"nodes[{node['id']}].cpu")
        require_nonnegative_integer(node["ram"], f"nodes[{node['id']}].ram")
    for service in data["services"]:
        require_nonnegative_integer(service["cpu"], f"services[{service['id']}].cpu")
        require_nonnegative_integer(service["ram"], f"services[{service['id']}].ram")
        allowed = service["allowed_nodes"]
        if not allowed:
            raise ValueError(f"У сервиса {service['id']} нет разрешённых узлов")
        unknown = set(allowed) - known_nodes
        if unknown:
            raise ValueError(f"У сервиса {service['id']} неизвестные allowed_nodes: {sorted(unknown)}")


def max_possible_load(data, node_id, resource_key):
    """Верхняя граница загрузки узла: сумма ресурсов всех допущенных сервисов."""
    return sum(
        require_nonnegative_integer(service[resource_key], f"services[{service['id']}].{resource_key}")
        for service in data["services"]
        if node_id in service["allowed_nodes"]
    )


def slack_weights(capacity):
    """Усечённое двоичное кодирование всех целых slack от 0 до capacity."""
    capacity = require_nonnegative_integer(capacity, "capacity")
    if capacity == 0:
        return []
    bit_count = capacity.bit_length()
    weights = [1 << k for k in range(bit_count - 1)]
    weights.append(capacity - sum(weights))
    return weights


def resolve_positive_penalty(penalty, key, parameter_name):
    """Принимает общий штраф или mapping: service_id/node_id -> штраф."""
    if isinstance(penalty, Mapping):
        if key not in penalty:
            raise KeyError(f"В {parameter_name} отсутствует штраф для {key!r}")
        value = penalty[key]
    else:
        value = penalty
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{parameter_name}[{key!r}] должен быть числом")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{parameter_name}[{key!r}] должен быть конечным и положительным")
    return value


def require_finite_nonnegative(value, field_name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{field_name} должен быть числом")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{field_name} должен быть конечным и неотрицательным")
    return value


def calculate_link_margins(data, relative=1e-3, absolute_floor=1e-12):
    """Возвращает маленький положительный отступ отдельно для каждого узла."""
    if not math.isfinite(relative) or relative <= 0:
        raise ValueError("relative должен быть конечным и положительным")
    if not math.isfinite(absolute_floor) or absolute_floor <= 0:
        raise ValueError("absolute_floor должен быть конечным и положительным")

    margins = {}
    for node in data["nodes"]:
        node_id = node["id"]
        activation_cost = require_finite_nonnegative(
            node["activation_cost"], f"nodes[{node_id}].activation_cost"
        )
        margins[node_id] = max(absolute_floor, relative * activation_cost)
    return margins


def create_variables(data):
    validate_resource_data(data)

    x = {}
    y = {}
    u_cpu = {}
    u_ram = {}
    variable_info = {}
    next_id = 0

    # Переменные размещения x[s, n]
    for service in data["services"]:
        service_id = service["id"]
        x[service_id] = {}

        for node_id in service["allowed_nodes"]:
            x[service_id][node_id] = next_id
            variable_info[next_id] = ("x", service_id, node_id)
            next_id += 1

    # Переменные активации y[n]
    for node in data["nodes"]:
        node_id = node["id"]
        y[node_id] = next_id
        variable_info[next_id] = ("y", node_id)
        next_id += 1

    # Slack создаём только для тех ресурсных ограничений,
    # которые теоретически могут быть нарушены.
    for node in data["nodes"]:
        node_id = node["id"]
        cpu_capacity = require_nonnegative_integer(
            node["cpu"], f"nodes[{node_id}].cpu"
        )
        ram_capacity = require_nonnegative_integer(
            node["ram"], f"nodes[{node_id}].ram"
        )

        u_cpu[node_id] = []
        u_ram[node_id] = []

        if max_possible_load(data, node_id, "cpu") > cpu_capacity:
            for k, weight in enumerate(slack_weights(cpu_capacity)):
                u_cpu[node_id].append(next_id)
                variable_info[next_id] = ("u_cpu", node_id, k, weight)
                next_id += 1

        if max_possible_load(data, node_id, "ram") > ram_capacity:
            for k, weight in enumerate(slack_weights(ram_capacity)):
                u_ram[node_id].append(next_id)
                variable_info[next_id] = ("u_ram", node_id, k, weight)
                next_id += 1

    return x, y, u_cpu, u_ram, variable_info


def create_bqm(num_variables):
    bqm = dimod.BinaryQuadraticModel({}, {}, 0.0, dimod.BINARY)
    for variable_id in range(num_variables):
        bqm.add_variable(variable_id, 0.0)
    return bqm


def add_assignment_penalty(bqm, services, x, penalty):
    for service in services:
        service_id = service["id"]
        allowed_nodes = service["allowed_nodes"]
        if not allowed_nodes:
            raise ValueError(f"У сервиса {service_id} нет разрешённых узлов")

        p_service = resolve_positive_penalty(
            penalty, service_id, "P_assign"
        )
        variables = [x[service_id][node_id] for node_id in allowed_nodes]

        # P_s * (sum_n x_sn - 1)^2
        bqm.offset += p_service
        for variable in variables:
            bqm.add_linear(variable, -p_service)

        for i in range(len(variables)):
            for j in range(i + 1, len(variables)):
                bqm.add_quadratic(
                    variables[i], variables[j], 2 * p_service
                )


def add_activation_cost(bqm, nodes, y):
    for node in nodes:
        node_id = node["id"]
        activation_cost = require_finite_nonnegative(
            node["activation_cost"], f"nodes[{node_id}].activation_cost"
        )
        bqm.add_linear(y[node_id], activation_cost)


def add_link_penalty(bqm, nodes, services, x, y, link_margin):
    nodes_by_id = {node["id"]: node for node in nodes}

    for service in services:
        service_id = service["id"]
        for node_id in service["allowed_nodes"]:
            activation_cost = require_finite_nonnegative(
                nodes_by_id[node_id]["activation_cost"],
                f"nodes[{node_id}].activation_cost"
            )

            # Можно передать общий отступ или отдельный для каждого узла.
            if isinstance(link_margin, Mapping):
                if node_id not in link_margin:
                    raise KeyError(f"В link_margin отсутствует узел {node_id!r}")
                margin = link_margin[node_id]
            else:
                margin = link_margin

            if isinstance(margin, bool) or not isinstance(margin, Real):
                raise ValueError(f"link_margin[{node_id!r}] должен быть числом")
            margin = float(margin)
            if not math.isfinite(margin) or margin <= 0:
                raise ValueError(f"link_margin[{node_id!r}] должен быть конечным и положительным")

            p_link = activation_cost + margin
            x_var = x[service_id][node_id]
            y_var = y[node_id]
            bqm.add_linear(x_var, p_link)
            bqm.add_quadratic(x_var, y_var, -p_link)


def add_replica_penalty(bqm, services, nodes, x, penalty):
    penalty = resolve_positive_penalty(penalty, "replica", "P_replica")
    zones = {node["id"]: node["zone"] for node in nodes}

    for i in range(len(services)):
        service_i = services[i]
        group_i = service_i.get("replica_group")
        if group_i is None:
            continue

        for j in range(i + 1, len(services)):
            service_j = services[j]
            if service_j.get("replica_group") != group_i:
                continue

            id_i = service_i["id"]
            id_j = service_j["id"]
            for node_i, var_i in x[id_i].items():
                for node_j, var_j in x[id_j].items():
                    if zones[node_i] == zones[node_j]:
                        bqm.add_quadratic(var_i, var_j, penalty)


def add_flow_cost(bqm, data, x):
    zones = {node["id"]: node["zone"] for node in data["nodes"]}
    same_zone_rate = require_finite_nonnegative(data["same_zone_rate"], "same_zone_rate")
    cross_zone_rate = require_finite_nonnegative(data["cross_zone_rate"], "cross_zone_rate")

    for flow in data["flows"]:
        service_i = flow["from"]
        service_j = flow["to"]
        volume = require_finite_nonnegative(flow["volume"], f"flow {service_i}->{service_j}.volume")
        for node_i, var_i in x[service_i].items():
            for node_j, var_j in x[service_j].items():
                if node_i == node_j:
                    continue
                rate = same_zone_rate if zones[node_i] == zones[node_j] else cross_zone_rate
                coefficient = volume * rate
                if coefficient != 0:
                    bqm.add_quadratic(var_i, var_j, coefficient)


def add_capacity_penalty(
    bqm,
    data,
    x,
    slack,
    service_resource_key,
    node_capacity_key,
    penalty
):
    for node in data["nodes"]:
        node_id = node["id"]
        capacity = require_nonnegative_integer(
            node[node_capacity_key], f"nodes[{node_id}].{node_capacity_key}"
        )

        # Если даже сумма всех потенциальных запросов не превышает ёмкость,
        # ограничение гарантированно выполняется и его не нужно кодировать.
        possible_load = max_possible_load(data, node_id, service_resource_key)
        if possible_load <= capacity:
            continue

        p_node = resolve_positive_penalty(
            penalty, node_id, node_capacity_key.upper() + "_penalty"
        )

        terms = []

        for service in data["services"]:
            service_id = service["id"]
            if node_id not in x[service_id]:
                continue

            weight = require_nonnegative_integer(
                service[service_resource_key],
                f"services[{service_id}].{service_resource_key}"
            )
            if weight:
                terms.append((x[service_id][node_id], weight))

        # Используем те же усечённые веса, с которыми создавались slack-биты.
        weights = slack_weights(capacity)
        if len(slack[node_id]) != len(weights):
            raise ValueError(
                f"Несогласованное число slack-переменных для {node_id}/{node_capacity_key}"
            )
        terms.extend(zip(slack[node_id], weights))

        # P * (sum_i w_i z_i - capacity)^2
        bqm.offset += p_node * capacity ** 2

        for variable, weight in terms:
            bqm.add_linear(
                variable,
                p_node * (weight ** 2 - 2 * capacity * weight)
            )

        for i in range(len(terms)):
            var_i, weight_i = terms[i]
            for j in range(i + 1, len(terms)):
                var_j, weight_j = terms[j]
                bqm.add_quadratic(
                    var_i,
                    var_j,
                    2 * p_node * weight_i * weight_j
                )


def add_cpu_penalty(bqm, data, x, u_cpu, penalty):
    add_capacity_penalty(
        bqm, data, x, u_cpu, "cpu", "cpu", penalty
    )


def add_ram_penalty(bqm, data, x, u_ram, penalty):
    add_capacity_penalty(
        bqm, data, x, u_ram, "ram", "ram", penalty
    )


def build_simple_bqm(
    data,
    P_assign,
    P_replica,
    P_CPU,
    P_RAM,
    link_margin=None
):
    # Единственная точка сборки модели.
    x, y, u_cpu, u_ram, variable_info = create_variables(data)
    bqm = create_bqm(len(variable_info))

    # Если отступ не задан, вычисляем его в масштабе реальных стоимостей.
    if link_margin is None:
        link_margin = calculate_link_margins(data)

    add_assignment_penalty(bqm, data["services"], x, P_assign)
    add_activation_cost(bqm, data["nodes"], y)
    add_link_penalty(
        bqm, data["nodes"], data["services"], x, y, link_margin
    )
    add_replica_penalty(
        bqm, data["services"], data["nodes"], x, P_replica
    )
    add_flow_cost(bqm, data, x)
    add_cpu_penalty(bqm, data, x, u_cpu, P_CPU)
    add_ram_penalty(bqm, data, x, u_ram, P_RAM)

    return bqm, x, y, u_cpu, u_ram, variable_info


import random
from math import gcd


def _prepare_greedy_context(data):
    """Один раз готовит индексы и проверяет поля, нужные жадному поиску."""
    validate_resource_data(data)

    nodes_by_id = {node["id"]: node for node in data["nodes"]}
    services_by_id = {service["id"]: service for service in data["services"]}
    zones = {node_id: node["zone"] for node_id, node in nodes_by_id.items()}

    activation = {
        node_id: require_finite_nonnegative(
            node["activation_cost"], f"nodes[{node_id}].activation_cost"
        )
        for node_id, node in nodes_by_id.items()
    }
    cpu_capacity = {
        node_id: require_nonnegative_integer(node["cpu"], f"nodes[{node_id}].cpu")
        for node_id, node in nodes_by_id.items()
    }
    ram_capacity = {
        node_id: require_nonnegative_integer(node["ram"], f"nodes[{node_id}].ram")
        for node_id, node in nodes_by_id.items()
    }

    same_rate = require_finite_nonnegative(data["same_zone_rate"], "same_zone_rate")
    cross_rate = require_finite_nonnegative(data["cross_zone_rate"], "cross_zone_rate")

    # Для каждого сервиса оставляем узлы, на которых он может поместиться сам.
    domains = {}
    for service_id, service in services_by_id.items():
        cpu = require_nonnegative_integer(
            service["cpu"], f"services[{service_id}].cpu"
        )
        ram = require_nonnegative_integer(
            service["ram"], f"services[{service_id}].ram"
        )
        if len(service["allowed_nodes"]) != len(set(service["allowed_nodes"])):
            raise ValueError(f"У сервиса {service_id} повторяются allowed_nodes")
        domains[service_id] = [
            node_id for node_id in service["allowed_nodes"]
            if cpu <= cpu_capacity[node_id] and ram <= ram_capacity[node_id]
        ]
        if not domains[service_id]:
            return {
                "impossible_reason":
                    f"Сервис {service_id} не помещается ни на один разрешённый узел",
            }

    # Группы реплик и доступные для каждой группы зоны.
    replica_members = {}
    for service_id, service in services_by_id.items():
        group = service.get("replica_group")
        if group is not None:
            replica_members.setdefault(group, []).append(service_id)

    replica_zones = {}
    for group, member_ids in replica_members.items():
        possible_zones = {
            zones[node_id]
            for service_id in member_ids
            for node_id in domains[service_id]
        }
        replica_zones[group] = possible_zones
        if len(possible_zones) < len(member_ids):
            return {
                "impossible_reason":
                    f"Для группы реплик {group!r} доступно {len(possible_zones)} зон "
                    f"на {len(member_ids)} сервисов",
            }

    # Список соседей: каждая исходная запись flow добавляется ровно один раз
    # при размещении второго конца; дублирующиеся записи не теряются.
    incident = {service_id: [] for service_id in services_by_id}
    for flow in data["flows"]:
        sid_i = flow["from"]
        sid_j = flow["to"]
        if sid_i not in services_by_id or sid_j not in services_by_id:
            raise ValueError(f"Поток с неизвестным сервисом: {sid_i!r}->{sid_j!r}")
        volume = require_finite_nonnegative(
            flow["volume"], f"flow {sid_i}->{sid_j}.volume"
        )
        if sid_i != sid_j:
            incident[sid_i].append((sid_j, volume))
            incident[sid_j].append((sid_i, volume))

    # Масштаб используется только для небольшого случайного допуска
    # к не строго лучшим жадным вариантам, не для штрафов QUBO.
    cost_scale = max(
        [0.0, *activation.values(),
         *(volume * max(same_rate, cross_rate)
           for flow in data["flows"]
           for volume in [float(flow["volume"])])]
    )

    # Приоритет: меньше домен, более тесная группа реплик,
    # затем более ресурсно-тяжёлый сервис.
    group_tightness = {}
    for group, member_ids in replica_members.items():
        tightness = len(member_ids) / max(1, len(replica_zones[group]))
        for service_id in member_ids:
            group_tightness[service_id] = tightness

    resource_pressure = {}
    for service_id, service in services_by_id.items():
        cpu = service["cpu"]
        ram = service["ram"]
        resource_pressure[service_id] = max(
            max(cpu / max(1, cpu_capacity[node_id]),
                ram / max(1, ram_capacity[node_id]))
            for node_id in domains[service_id]
        )

    return {
        "nodes_by_id": nodes_by_id,
        "services_by_id": services_by_id,
        "zones": zones,
        "activation": activation,
        "cpu_capacity": cpu_capacity,
        "ram_capacity": ram_capacity,
        "domains": domains,
        "replica_members": replica_members,
        "replica_zones": replica_zones,
        "incident": incident,
        "same_rate": same_rate,
        "cross_rate": cross_rate,
        "cost_scale": cost_scale,
        "group_tightness": group_tightness,
        "resource_pressure": resource_pressure,
        "impossible_reason": None,
    }


def _placement_is_feasible(data, placement, context=None):
    """Проверяет все исходные ограничения для полного placement."""
    if context is None:
        context = _prepare_greedy_context(data)
    if context.get("impossible_reason"):
        return False

    services = context["services_by_id"]
    if set(placement) != set(services):
        return False

    cpu_load = {node_id: 0 for node_id in context["nodes_by_id"]}
    ram_load = {node_id: 0 for node_id in context["nodes_by_id"]}
    group_zones = {}

    for service_id, node_id in placement.items():
        if node_id not in context["domains"][service_id]:
            return False
        service = services[service_id]
        cpu_load[node_id] += service["cpu"]
        ram_load[node_id] += service["ram"]
        group = service.get("replica_group")
        if group is not None:
            zone = context["zones"][node_id]
            used = group_zones.setdefault(group, set())
            if zone in used:
                return False
            used.add(zone)

    for node_id in cpu_load:
        if cpu_load[node_id] > context["cpu_capacity"][node_id]:
            return False
        if ram_load[node_id] > context["ram_capacity"][node_id]:
            return False
    return True


def calculate_placement_cost(data, placement, context=None):
    """Настоящая стоимость допустимого размещения: активация + flows."""
    if context is None:
        context = _prepare_greedy_context(data)
    if context.get("impossible_reason"):
        raise ValueError(context["impossible_reason"])
    if not _placement_is_feasible(data, placement, context):
        raise ValueError("Нельзя вычислить U: placement недопустим или неполон")

    used_nodes = set(placement.values())
    total = sum(context["activation"][node_id] for node_id in used_nodes)

    for flow in data["flows"]:
        sid_i = flow["from"]
        sid_j = flow["to"]
        node_i = placement[sid_i]
        node_j = placement[sid_j]
        if node_i == node_j:
            rate = 0.0
        elif context["zones"][node_i] == context["zones"][node_j]:
            rate = context["same_rate"]
        else:
            rate = context["cross_rate"]
        total += float(flow["volume"]) * rate

    return total


def _group_forward_check(
    service_id, node_id, placement, cpu_load, ram_load,
    used_group_zones, context
):
    """Быстрая необходимая проверка: после выбора остаётся достаточно зон группы."""
    service = context["services_by_id"][service_id]
    group = service.get("replica_group")
    if group is None:
        return True

    new_used_zones = set(used_group_zones.get(group, ()))
    new_used_zones.add(context["zones"][node_id])
    remaining = [
        sid for sid in context["replica_members"][group]
        if sid != service_id and sid not in placement
    ]
    if not remaining:
        return True

    possible_union = set()
    for other_id in remaining:
        other = context["services_by_id"][other_id]
        feasible_zones = set()
        for candidate_node in context["domains"][other_id]:
            zone = context["zones"][candidate_node]
            if zone in new_used_zones:
                continue
            extra_cpu = service["cpu"] if candidate_node == node_id else 0
            extra_ram = service["ram"] if candidate_node == node_id else 0
            if cpu_load[candidate_node] + extra_cpu + other["cpu"] > context["cpu_capacity"][candidate_node]:
                continue
            if ram_load[candidate_node] + extra_ram + other["ram"] > context["ram_capacity"][candidate_node]:
                continue
            feasible_zones.add(zone)
        if not feasible_zones:
            return False
        possible_union.update(feasible_zones)

    return len(possible_union) >= len(remaining)


def find_greedy_placements(data, restarts=16, max_results=8, seed=42):
    """Несколько randomized-greedy запусков. Возвращает допустимые incumbents по стоимости.

    Это эвристика: отсутствие результата не доказывает невыполнимость входа.
    Жадные placement используются только для U и initial_states, не выводятся как ответ.
    """
    if restarts < 1 or max_results < 1:
        raise ValueError("restarts и max_results должны быть положительными")

    context = _prepare_greedy_context(data)
    if context.get("impossible_reason"):
        return [], context["impossible_reason"]

    rng = random.Random(seed)
    service_ids = list(context["services_by_id"])
    found = {}

    for attempt in range(restarts):
        # Перемешивание до стабильной сортировки меняет порядок среди равных
        # по ограниченности сервисов, не теряя fail-first эвристику.
        order = service_ids[:]
        rng.shuffle(order)
        order.sort(key=lambda sid: (
            len(context["domains"][sid]),
            -context["group_tightness"].get(sid, 0.0),
            -context["resource_pressure"][sid],
        ))

        placement = {}
        cpu_load = {node_id: 0 for node_id in context["nodes_by_id"]}
        ram_load = {node_id: 0 for node_id in context["nodes_by_id"]}
        node_counts = {node_id: 0 for node_id in context["nodes_by_id"]}
        used_group_zones = {}
        failed = False

        for service_id in order:
            service = context["services_by_id"][service_id]
            group = service.get("replica_group")
            candidates = []

            for node_id in context["domains"][service_id]:
                if cpu_load[node_id] + service["cpu"] > context["cpu_capacity"][node_id]:
                    continue
                if ram_load[node_id] + service["ram"] > context["ram_capacity"][node_id]:
                    continue
                zone = context["zones"][node_id]
                if group is not None and zone in used_group_zones.get(group, set()):
                    continue
                if not _group_forward_check(
                    service_id, node_id, placement, cpu_load, ram_load,
                    used_group_zones, context
                ):
                    continue

                # Приращение настоящей стоимости относительно уже размещённых сервисов.
                delta_cost = context["activation"][node_id] if node_counts[node_id] == 0 else 0.0
                for other_id, volume in context["incident"][service_id]:
                    if other_id not in placement:
                        continue
                    other_node = placement[other_id]
                    if node_id == other_node:
                        rate = 0.0
                    elif zone == context["zones"][other_node]:
                        rate = context["same_rate"]
                    else:
                        rate = context["cross_rate"]
                    delta_cost += volume * rate

                new_cpu = cpu_load[node_id] + service["cpu"]
                new_ram = ram_load[node_id] + service["ram"]
                cpu_cap = context["cpu_capacity"][node_id]
                ram_cap = context["ram_capacity"][node_id]
                pressure = (
                    (new_cpu / cpu_cap) ** 2 if cpu_cap else 0.0
                ) + (
                    (new_ram / ram_cap) ** 2 if ram_cap else 0.0
                )
                candidates.append((delta_cost, pressure, node_id))

            if not candidates:
                failed = True
                break

            candidates.sort(key=lambda item: (item[0], item[1]))
            best_delta = candidates[0][0]
            tolerance = max(1e-15, 0.02 * max(context["cost_scale"], best_delta))
            restricted = [
                candidate for candidate in candidates
                if candidate[0] <= best_delta + tolerance
            ][:3]

            if attempt == 0 or len(restricted) == 1:
                chosen = restricted[0]
            else:
                # В последующих запусках допускаем небольшую диверсификацию.
                chosen = rng.choices(
                    restricted,
                    weights=[1.0 / (i + 1) for i in range(len(restricted))],
                    k=1,
                )[0]

            chosen_node = chosen[2]
            placement[service_id] = chosen_node
            cpu_load[chosen_node] += service["cpu"]
            ram_load[chosen_node] += service["ram"]
            node_counts[chosen_node] += 1
            if group is not None:
                used_group_zones.setdefault(group, set()).add(
                    context["zones"][chosen_node]
                )

        if failed or len(placement) != len(service_ids):
            continue
        if not _placement_is_feasible(data, placement, context):
            continue

        cost = calculate_placement_cost(data, placement, context)
        key = tuple(placement[sid] for sid in service_ids)
        previous = found.get(key)
        if previous is None or cost < previous["cost"]:
            found[key] = {"placement": placement.copy(), "cost": cost}

        if len(found) >= max_results * 4:
            # Не даём хранению кандидатов расти без необходимости.
            found = dict(sorted(found.items(), key=lambda item: item[1]["cost"])[:max_results * 2])

    results = sorted(found.values(), key=lambda item: item["cost"])
    return results[:max_results], None


def _resource_gcd(data, node_id, resource_key, capacity_key):
    """gcd ёмкости и всех запросов сервисов, потенциально допущенных на узел."""
    value = require_nonnegative_integer(
        next(node[capacity_key] for node in data["nodes"] if node["id"] == node_id),
        f"node {node_id}.{capacity_key}"
    )
    for service in data["services"]:
        if node_id in service["allowed_nodes"]:
            demand = require_nonnegative_integer(
                service[resource_key], f"service {service['id']}.{resource_key}"
            )
            value = gcd(value, demand)
    return max(1, value)


def choose_qubo_penalties(data, incumbent_cost, penalty_factor=1.05):
    """Безопасные начальные штрафы из стоимости допустимого incumbent U.

    Для assign/replica минимальное нарушение равно 1.
    Для ресурса остаток перегрузки кратен gcd(capacity, demands),
    поэтому P_resource * gcd^2 > U достаточно.
    """
    U = require_finite_nonnegative(incumbent_cost, "incumbent_cost")
    if isinstance(penalty_factor, bool) or not isinstance(penalty_factor, Real):
        raise ValueError("penalty_factor должен быть числом")
    penalty_factor = float(penalty_factor)
    if not math.isfinite(penalty_factor) or penalty_factor <= 1.0:
        raise ValueError("penalty_factor должен быть конечным и больше 1")

    ulp_base = U if U > 0 else 1.0
    margin = max((penalty_factor - 1.0) * U, 16.0 * math.ulp(ulp_base))
    safe_base = U + margin
    if safe_base <= U:
        safe_base = math.nextafter(U, math.inf)

    P_assign = {service["id"]: safe_base for service in data["services"]}
    P_replica = safe_base
    P_CPU = {}
    P_RAM = {}
    cpu_gcd = {}
    ram_gcd = {}

    for node in data["nodes"]:
        node_id = node["id"]
        cpu_capacity = require_nonnegative_integer(node["cpu"], f"nodes[{node_id}].cpu")
        ram_capacity = require_nonnegative_integer(node["ram"], f"nodes[{node_id}].ram")

        possible_cpu = max_possible_load(data, node_id, "cpu")
        if possible_cpu > cpu_capacity:
            g = _resource_gcd(data, node_id, "cpu", "cpu")
            cpu_gcd[node_id] = g
            P_CPU[node_id] = safe_base / (g * g)

        possible_ram = max_possible_load(data, node_id, "ram")
        if possible_ram > ram_capacity:
            g = _resource_gcd(data, node_id, "ram", "ram")
            ram_gcd[node_id] = g
            P_RAM[node_id] = safe_base / (g * g)

    parameters = {
        "P_assign": P_assign,
        "P_replica": P_replica,
        "P_CPU": P_CPU,
        "P_RAM": P_RAM,
        "link_margin": calculate_link_margins(data),
    }
    report = {
        "U": U,
        "penalty_floor": safe_base,
        "penalty_factor": penalty_factor,
        "margin": margin,
        "cpu_gcd": cpu_gcd,
        "ram_gcd": ram_gcd,
    }
    return parameters, report


def _encode_integer_with_weights(value, weights):
    """Возвращает биты, сумма весов которых точно равна value."""
    value = require_nonnegative_integer(value, "slack_value")
    bits = [0] * len(weights)
    remaining = value
    # Усечённые веса образуют complete sequence; descending greedy точен.
    for index in sorted(range(len(weights)), key=lambda i: weights[i], reverse=True):
        weight = weights[index]
        if weight <= remaining:
            bits[index] = 1
            remaining -= weight
    if remaining != 0:
        raise ValueError(f"Не удалось закодировать slack={value} весами {weights}")
    return bits


def encode_placement_initial_state(
    data, placement, x, y, u_cpu, u_ram, variable_info
):
    """Кодирует допустимый placement во все бинарные переменные текущего BQM."""
    context = _prepare_greedy_context(data)
    if not _placement_is_feasible(data, placement, context):
        raise ValueError("Начальное состояние требует допустимого полного placement")

    state = {variable_id: 0 for variable_id in variable_info}
    used_nodes = set(placement.values())

    for service_id, node_id in placement.items():
        state[x[service_id][node_id]] = 1

    for node_id, variable in y.items():
        state[variable] = int(node_id in used_nodes)

    for node in data["nodes"]:
        node_id = node["id"]
        cpu_load = sum(
            service["cpu"]
            for service in data["services"]
            if placement[service["id"]] == node_id
        )
        ram_load = sum(
            service["ram"]
            for service in data["services"]
            if placement[service["id"]] == node_id
        )

        cpu_weights = slack_weights(node["cpu"])
        cpu_bits = _encode_integer_with_weights(
            node["cpu"] - cpu_load, cpu_weights
        ) if u_cpu[node_id] else []
        if len(cpu_bits) != len(u_cpu[node_id]):
            raise ValueError(f"Несогласованные CPU slack-биты на {node_id}")
        for variable, bit in zip(u_cpu[node_id], cpu_bits):
            state[variable] = bit

        ram_weights = slack_weights(node["ram"])
        ram_bits = _encode_integer_with_weights(
            node["ram"] - ram_load, ram_weights
        ) if u_ram[node_id] else []
        if len(ram_bits) != len(u_ram[node_id]):
            raise ValueError(f"Несогласованные RAM slack-биты на {node_id}")
        for variable, bit in zip(u_ram[node_id], ram_bits):
            state[variable] = bit

    return state


def prepare_qubo_for_annealing(
    data,
    greedy_restarts=16,
    max_initial_states=8,
    penalty_factor=1.05,
    seed=42,
    num_reads=16,
    num_sweeps=1000,
):
    """Готовит BQM, безопасные штрафы, жадные incumbents и initial_states.

    Функция НЕ запускает отжиг и НЕ выводит placement как ответ.
    Возвращает setup, который можно передать в neal.SimulatedAnnealingSampler.sample.
    """
    greedy_results, reason = find_greedy_placements(
        data,
        restarts=greedy_restarts,
        max_results=max_initial_states,
        seed=seed,
    )
    if not greedy_results:
        detail = reason or "Жадные попытки не нашли допустимое размещение"
        raise RuntimeError(
            detail + ". Это не доказывает невыполнимость входа; увеличьте greedy_restarts "
            "или улучшите эвристику построения."
        )

    incumbent = greedy_results[0]
    U = incumbent["cost"]
    penalty_parameters, penalty_report = choose_qubo_penalties(
        data, U, penalty_factor=penalty_factor
    )

    # Единая точка сборки модели — build_simple_bqm.
    bqm, x, y, u_cpu, u_ram, variable_info = build_simple_bqm(
        data, **penalty_parameters
    )

    initial_states = []
    seen_states = set()
    for result in greedy_results[:max_initial_states]:
        state = encode_placement_initial_state(
            data, result["placement"], x, y, u_cpu, u_ram, variable_info
        )
        state_key = tuple(state[vid] for vid in sorted(state))
        if state_key in seen_states:
            continue
        seen_states.add(state_key)

        # На корректном feasible state все штрафы нулевые,
        # поэтому энергия должна совпасть с настоящей стоимостью placement.
        energy = bqm.energy(state)
        if not math.isclose(energy, result["cost"], rel_tol=1e-9, abs_tol=1e-10):
            raise AssertionError(
                f"QUBO energy {energy} != placement cost {result['cost']}"
            )
        initial_states.append(state)

    if not initial_states:
        raise AssertionError("Не удалось сформировать ни одного initial_state")

    # Neal принимает список samples-like начальных состояний.
    # При числе reads больше числа заданных состояний начальные состояния будут циклически повторяться; все запуски стартуют из допустимого размещения.
    reads = max(int(num_reads), len(initial_states))
    anneal_config = {
        "num_reads": reads,
        "num_sweeps": int(num_sweeps),
        "beta_range": None,  # автоматический диапазон neal на первом baseline-запуске
        "beta_schedule_type": "geometric",
        "initial_states": initial_states,
        "initial_states_generator": "tile",
        "seed": int(seed),
    }

    return {
        "bqm": bqm,
        "x": x,
        "y": y,
        "u_cpu": u_cpu,
        "u_ram": u_ram,
        "variable_info": variable_info,
        "greedy_candidates": greedy_results,
        "incumbent_placement": incumbent["placement"],
        "U": U,
        "penalty_parameters": penalty_parameters,
        "penalty_report": penalty_report,
        "initial_states": initial_states,
        "anneal_config": anneal_config,
    }


import json
import sys
import time


def decode_sample_placement(sample, data, x):
    """Декодирует x-биты. Возвращает None, если у сервиса не ровно одно назначение."""
    placement = {}
    for service in data["services"]:
        service_id = service["id"]
        selected = [
            node_id
            for node_id in service["allowed_nodes"]
            if int(sample[x[service_id][node_id]]) == 1
        ]
        if len(selected) != 1:
            return None
        placement[service_id] = selected[0]
    return placement


def _candidate_from_placement(placement, data, setup, context, source, sample_energy=None):
    """Проверяет placement и пересобирает канонические вспомогательные биты."""
    if placement is None or not _placement_is_feasible(data, placement, context):
        return None

    cost = calculate_placement_cost(data, placement, context)
    canonical_state = encode_placement_initial_state(
        data,
        placement,
        setup["x"],
        setup["y"],
        setup["u_cpu"],
        setup["u_ram"],
        setup["variable_info"],
    )
    canonical_energy = float(setup["bqm"].energy(canonical_state))

    # На допустимом placement все штрафы обязаны обращаться в ноль.
    if not math.isclose(canonical_energy, cost, rel_tol=1e-9, abs_tol=1e-10):
        raise AssertionError(
            f"Каноническая энергия QUBO {canonical_energy} != стоимость {cost}"
        )

    return {
        "placement": dict(placement),
        "cost": float(cost),
        "qubo_energy": canonical_energy,
        "sample_energy": sample_energy,
        "source": source,
    }


def evaluate_anneal_samples(sampleset, data, setup, context=None):
    """Из результатов отжига извлекает допустимые placements и их настоящую стоимость."""
    if context is None:
        context = _prepare_greedy_context(data)

    candidates = {}
    energies = sampleset.record.energy

    # ВАЖНО: record.energy хранится в исходном порядке записей.
    # samples() по умолчанию сортирует состояния по энергии, поэтому здесь
    # явно отключаем сортировку, чтобы sample и reported_energy совпадали.
    for sample_view, reported_energy in zip(
        sampleset.samples(sorted_by=None), energies
    ):
        sample = dict(sample_view)
        reported_energy = float(reported_energy)
        calculated_energy = float(setup["bqm"].energy(sample))
        if not math.isclose(
            calculated_energy, reported_energy, rel_tol=1e-8, abs_tol=1e-8
        ):
            raise AssertionError("Энергия SampleSet не совпадает с энергией BQM")

        placement = decode_sample_placement(sample, data, setup["x"])
        if placement is None:
            continue
        if not _placement_is_feasible(data, placement, context):
            continue

        candidate = _candidate_from_placement(
            placement,
            data,
            setup,
            context,
            source="anneal_sample",
            sample_energy=reported_energy,
        )
        if candidate is None:
            continue

        # При допустимом x некорректные y/slack можно безопасно восстановить.
        # Каноническая энергия не должна быть выше энергии исходного sample.
        if candidate["qubo_energy"] > reported_energy + 1e-8 * max(1.0, abs(reported_energy)):
            raise AssertionError("Нормализация y/slack увеличила энергию BQM")

        key = tuple(candidate["placement"][s["id"]] for s in data["services"])
        previous = candidates.get(key)
        if previous is None or candidate["cost"] < previous["cost"]:
            candidates[key] = candidate

    return sorted(candidates.values(), key=lambda item: item["cost"])


def out(placement, stream=None):
    """Печатает одну строку протокола соревнования; stdout используется только для JSON."""
    if stream is None:
        stream = sys.stdout
    print(json.dumps({"placement": placement}, separators=(",", ":")), file=stream, flush=True)


DEFAULT_ANNEAL_BATCHES = (
    (1, 25),
    (1, 60),
    (2, 120),
    (2, 250),
    (4, 400),
)


def run_qubo_search(
    setup,
    data,
    time_budget_seconds=8.5,
    max_batches=None,
    batch_plan=DEFAULT_ANNEAL_BATCHES,
    sampler=None,
    emit=True,
    output_stream=None,
    max_output_lines=256,
):
    """Выполняет QUBO-отжиг партиями и возвращает лучшее допустимое решение.

    Первое решение (включая warm-start fallback) рассматривается только после
    завершения первой партии annealing. Самостоятельного жадного вывода нет.
    """
    if sampler is None:
        try:
            import neal
        except ImportError as exc:
            raise RuntimeError("Для отжига требуется dwave-neal (import neal)") from exc
        sampler = neal.SimulatedAnnealingSampler()

    if not batch_plan:
        raise ValueError("batch_plan не должен быть пустым")
    if max_batches is not None and max_batches < 1:
        raise ValueError("max_batches должен быть положительным")

    initial_states = setup["initial_states"]
    if not initial_states:
        raise ValueError("В setup нет начальных состояний")

    context = _prepare_greedy_context(data)
    started = time.perf_counter()
    deadline = started + max(0.0, float(time_budget_seconds))
    base_seed = int(setup["anneal_config"].get("seed", 42))

    best = None
    batch_index = 0
    stats = {
        "batches": 0,
        "reads": 0,
        "samples_seen": 0,
        "valid_samples": 0,
        "updates": 0,
        "output_lines": 0,
        "search_seconds": 0.0,
        "batch_seconds": [],
    }

    while True:
        if max_batches is not None:
            if batch_index >= max_batches:
                break
        elif batch_index > 0 and time.perf_counter() >= deadline:
            break

        reads, sweeps = batch_plan[min(batch_index, len(batch_plan) - 1)]
        reads = max(1, int(reads))
        sweeps = max(1, int(sweeps))

        # Ротируем warm starts. Если их меньше reads, neal повторит их через tile.
        take = min(reads, len(initial_states))
        start_index = (batch_index * max(1, take)) % len(initial_states)
        batch_initial_states = [
            initial_states[(start_index + offset) % len(initial_states)]
            for offset in range(take)
        ]

        config = dict(setup["anneal_config"])
        config.update({
            "num_reads": reads,
            "num_sweeps": sweeps,
            "initial_states": batch_initial_states,
            "initial_states_generator": "tile",
            "beta_range": None,
            "beta_schedule_type": "geometric",
            "seed": (base_seed + batch_index) % (2**31 - 1),
        })

        batch_started = time.perf_counter()
        sampleset = sampler.sample(setup["bqm"], **config)
        batch_seconds = time.perf_counter() - batch_started

        batch_candidates = evaluate_anneal_samples(
            sampleset, data, setup, context
        )
        stats["samples_seen"] += len(sampleset)
        stats["valid_samples"] += len(batch_candidates)
        stats["reads"] += reads
        stats["batches"] += 1
        stats["batch_seconds"].append(batch_seconds)

        # Сохраняем лучший warm-start только ПОСЛЕ того, как он реально был
        # передан отжигу и первая QUBO-партия завершилась. Это резервный incumbent.
        if batch_index == 0:
            seed_placement = decode_sample_placement(
                initial_states[0], data, setup["x"]
            )
            seed_candidate = _candidate_from_placement(
                seed_placement,
                data,
                setup,
                context,
                source="annealed_warm_start_fallback",
                sample_energy=float(setup["bqm"].energy(initial_states[0])),
            )
            if seed_candidate is not None:
                batch_candidates.append(seed_candidate)

        if batch_candidates:
            batch_best = min(batch_candidates, key=lambda item: item["cost"])
            tolerance = 1e-12 * max(1.0, abs(batch_best["cost"]), abs(best["cost"]) if best else 0.0)
            if best is None or batch_best["cost"] < best["cost"] - tolerance:
                best = batch_best
                stats["updates"] += 1
                if emit and stats["output_lines"] < max_output_lines:
                    out(best["placement"], stream=output_stream)
                    stats["output_lines"] += 1

        batch_index += 1

    stats["search_seconds"] = time.perf_counter() - started
    return best, stats


def solve_qubo(
    data,
    time_limit_seconds=9.2,
    greedy_restarts=16,
    max_initial_states=8,
    penalty_factor=1.05,
    seed=42,
    emit=True,
    sampler=None,
):
    """Полный конвейер: жадные warm starts -> штрафы -> BQM -> Neal -> best valid output."""
    started = time.perf_counter()

    setup = prepare_qubo_for_annealing(
        data,
        greedy_restarts=greedy_restarts,
        max_initial_states=max_initial_states,
        penalty_factor=penalty_factor,
        seed=seed,
        num_reads=max(1, max_initial_states),
        num_sweeps=1000,
    )
    preparation_seconds = time.perf_counter() - started

    remaining = max(0.0, float(time_limit_seconds) - preparation_seconds)
    best, stats = run_qubo_search(
        setup,
        data,
        time_budget_seconds=remaining,
        sampler=sampler,
        emit=emit,
    )
    stats["preparation_seconds"] = preparation_seconds
    stats["total_seconds"] = time.perf_counter() - started
    stats["time_limit_seconds"] = float(time_limit_seconds)
    return best, setup, stats


def main(data):
    best, setup, stats = solve_qubo(
        data,
        time_limit_seconds=9.2,
        greedy_restarts=16,
        max_initial_states=8,
        penalty_factor=1.05,
        seed=42,
        emit=True,
    )
    # Возвращаем значение для локальной отладки; повторно в stdout не печатаем.
    return best["placement"] if best is not None else None


# Для запуска в solution.py:
# if __name__ == "__main__":
#     main(json.load(sys.stdin))


if __name__ == "__main__":
    input_data = json.load(sys.stdin)
    main(input_data)
