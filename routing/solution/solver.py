"""Оптимизация доставки с генерацией маршрутов и оценкой неперебранных вариантов."""

import argparse
import csv
import json
from heapq import heappop, heappush, nsmallest
from pathlib import Path
from time import process_time

import numpy as np
from highspy import Highs, HighsVarType, SolutionStatus, kHighsInf

from routes import DROP, Vehicle, fine, fleet_beam, tail_bounds


def bits(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def insert(pool, route):
    # При одинаковом покрытии и штрафах за совместные доставки нужен лишь самый дешёвый план.
    key = route.mask, route.shared
    if key not in pool or pool[key].cost > route.cost:
        pool[key] = route
        return True
    return False


def master(pools, demand, integer=False, seconds=5, center=None, alpha=0.):
    """Не более одного маршрута на курьера. В LP берём средний штраф за совместную доставку."""
    h = Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("random_seed", 0)
    h.setOptionValue("mip_rel_gap", 0.0)
    h.setOptionValue("time_limit", seconds)
    n = len(demand)
    for count in demand:
        h.addRow(count, count, 0, [], [])
    for _ in pools:
        h.addRow(-kHighsInf, 1, 0, [], [])

    # Первые n переменных отвечают за отказ от заказа целиком.
    costs = [DROP / 1000] * n
    starts = list(range(n))
    indices = list(range(n))
    values = list(demand)
    columns = []
    penalties = {}
    for k, pool in enumerate(pools):
        for r in pool.values():
            j = len(costs)
            columns.append((k, r))
            starts.append(len(indices))
            rows = [n + k, *bits(r.mask)]
            indices.extend(rows)
            values.extend([1] * len(rows))
            cost = r.cost
            if integer:
                for i, penalty in r.shared:
                    cost -= penalty // 2
                    if penalty:
                        penalties.setdefault((i, k), []).append((j, penalty / 1000))
            costs.append(cost / 1000)
    m = len(costs)
    h.addCols(m, costs, [0] * m, [kHighsInf] * m, len(indices), starts, indices, values)
    if integer:
        h.changeColsIntegrality(m, range(m), [HighsVarType.kInteger] * m)
        # Одна переменная на совместную доставку ограничена снизу штрафом каждого курьера.
        z = {}
        for (i, k), terms in penalties.items():
            if i not in z:
                z[i] = h.getNumCol()
                h.addCol(1, 0, kHighsInf, 0, [], [])
            ids, coeff = zip(*terms)
            h.addRow(0, kHighsInf, len(ids) + 1, [z[i], *ids], [1, *(-a for a in coeff)])
    # При генерации столбцов ограничиваем резкие изменения цен в LP.
    if center is not None:
        for j, x in enumerate(center):
            h.addCol(x / 1000, 0, alpha, 1, [j], [1])
            h.addCol(-x / 1000, 0, alpha, 1, [j], [-1])
    h.run()
    sol = h.getSolution()
    if not integer:
        if not sol.dual_valid:
            return [DROP // d for d in demand], [0] * len(pools)
        dual = [round(x * 1000) for x in sol.row_dual]
        prices = [min(d, DROP // count) for d, count in zip(dual, demand)]
        return prices, [min(d, 0) for d in dual[n:]]
    if h.getInfo().primal_solution_status != SolutionStatus.kSolutionStatusFeasible:
        return [], 0
    chosen = [col for col, x in zip(columns, sol.col_value[n:]) if x > 0.5]
    lower = h.getInfo().mip_dual_bound
    return chosen, max(0, round(lower * 1000)) if np.isfinite(lower) else 0


def objective(routes, demand):
    cost = sum(r.cost for _, r in routes)
    pairs = {}
    counts = [0] * len(demand)
    for k, r in routes:
        for i in bits(r.mask):
            counts[i] += 1
        for i, penalty in r.shared:
            pairs.setdefault(i, []).append(penalty)
    if any(c not in (0, d) for c, d in zip(counts, demand)):
        raise ValueError("Invalid coverage")
    return cost + DROP * counts.count(0) + sum(abs(a - b) // 2 for a, b in pairs.values())


def beam(v, pool, prices, target, width):
    """Поиск перспективных столбцов по слоям. На доказательство границы не влияет."""
    layer = [(v.empty, 0)]
    changed = False
    while layer:
        best = {}
        for route, reward in layer:
            for r in v.extend(route):
                j = r.trips[-1][-1]
                gain = reward + prices[j]
                score = r.cost - gain
                if score > DROP or (r.mask in best and score >= best[r.mask][0]):
                    continue
                best[r.mask] = score, r, gain
        layer = []
        for score, r, gain in nsmallest(width, best.values(), key=lambda x: x[0]):
            if score < target:
                changed |= insert(pool, r)
            layer.append((r, gain))
    return changed


def enumerate_routes(v, pool, prices, tail, limit, cap, pool_limit, deadline):
    """Сначала раскрываем узел с наименьшей оценкой продолжения."""
    if not tail:
        return limit
    excluded = limit
    queue = [(-10**18, 0, v.empty, 0)]
    serial = 0
    for it in range(cap):
        if it % 256 == 0 and process_time() >= deadline:
            break
        if not queue or queue[0][0] >= excluded:
            break
        parent, _, route, reward = heappop(queue)
        for r in v.extend(route):
            j = r.trips[-1][-1]
            gain = reward + prices[j]
            score = r.cost - gain
            if score < limit:
                if len(pool) < pool_limit:
                    insert(pool, r)
                else:
                    excluded = min(excluded, score)
            node = v.dest[j]
            travel = v.time[node][0]
            t = r.end - travel
            step, unit, estimates = tail[node]
            bound = score - 500 * travel - v.dist[node][0]
            bound += estimates[min(t // step, len(estimates) - 1)][r.volume // unit]
            if bound < excluded:
                serial += 1
                heappush(queue, (max(parent, bound), serial, r, gain))
        if len(queue) > 25000:
            queue = nsmallest(10000, queue)
            excluded = min(excluded, queue.pop()[0])
    return min(excluded, queue[0][0]) if queue else excluded


def check_structure(orders, vehicles):
    """Проверяем свойства входных данных, на которых основано сокращение перебора."""
    for o in orders:
        if bool(o["pickup_node"]) != o["consequent"]:
            raise ValueError("Expected consecutive agent deliveries")
        if not o["pickup_node"] and o["pickup_tw_to"] is not None:
            raise ValueError("Depot with pickup deadline")
        if o["oversize"] and o["pickup_node"]:
            raise ValueError("Oversize pickup outside depot")
    for v in vehicles:
        nodes = [0] + [v.dest[j] for j in v.allowed] + [v.pick[j] for j in v.allowed if v.pick[j]]
        times = np.array(v.time)[np.ix_(nodes, nodes)]
        if (len(set(nodes)) != len(nodes) or v.time[0][0] or v.dist[0][0]
                or np.any(times[:, None, :] > times[:, :, None] + times[None, :, :])):
            raise ValueError("Expected distinct stops and metric durations for eligible nodes")


def direct_prices(vehicles, demand):
    # Любая доставка требует как минимум одного входящего ребра и не может
    # состояться раньше, чем при прямой поездке с учётом готовности заказа.
    prices = [DROP // d for d in demand]
    for v in vehicles:
        for route in v.extend(v.empty):
            j = route.trips[0][0]
            b = v.dest[j]
            arrival = max(v.start + v.time[0][v.pick[j]], v.ready[j]) + v.time[v.pick[j]][b]
            edge = min(500 * row[b] + v.dist[u][b] for u, row in enumerate(v.time) if u != b)
            prices[j] = min(prices[j], fine(arrival - v.due[j]) // demand[j] + edge)
    return prices


def reduced(r, prices):
    return r.cost - sum(prices[i] for i in bits(r.mask))


def shortlist(pools, prices, width):
    """Малая подзадача для быстрого получения допустимого целого плана."""
    small = []
    for pool in pools:
        ordered = nsmallest(width, pool.values(), key=lambda r: reduced(r, prices))
        small.append({(r.mask, r.shared): r for r in ordered})
    return small


def neighbors(v, current, prices):
    """Перестановки, вставки и замены заказа с повторным выбором мест возврата."""
    order = sum(current.trips, ())

    def split(seq):
        if seq not in cache:
            candidates = [r for p in split(seq[:-1]) for r in v.extend(p, seq[-1:])]
            cache[seq] = nsmallest(2, candidates, key=lambda r: r.cost)
        return cache[seq]

    pool = {}
    if current.mask:
        insert(pool, current)
    for skip in range(len(order) + 1):
        cache = {(): [v.empty]}
        kept = order[:skip] + order[skip + 1:]
        if kept:
            for r in split(kept):
                insert(pool, r)
        variants = {}
        for j in v.allowed:
            if j in kept:
                continue
            for pos in range(len(kept) + 1):
                for r in split(kept[:pos] + (j,) + kept[pos:]):
                    insert(variants, r)
        for r in nsmallest(12, variants.values(), key=lambda r: reduced(r, prices)):
            insert(pool, r)
    return pool


def refine(vehicles, chosen, demand, prices, deadline):
    previous = {}
    pools = [{} for v in vehicles]
    for _ in range(14):
        current = dict(chosen)
        for k, v in enumerate(vehicles):
            if process_time() >= deadline:
                return chosen
            if k not in previous or current.get(k) != previous[k]:
                pools[k] = neighbors(v, current.get(k, v.empty), prices)
                previous[k] = current.get(k)
        candidate, _ = master(pools, demand, True, 1)
        if objective(candidate, demand) >= objective(chosen, demand):
            break
        chosen = candidate
    return chosen


def price_routes(vehicles, pools, prices, mu, margin, step, cap, deadline, fresh_limit=None):
    """Границы по курьерам и минимальная доплата за пропущенный маршрут."""
    bounds, missing, tails = [], [], {}
    found = False
    for v, pool, target in zip(vehicles, pools, mu):
        if process_time() >= deadline:
            return None
        key = v.kind, tuple(v.allowed), v.finish, v.max_v
        if key not in tails:
            tails[key] = tail_bounds(v, prices, step, strong=fresh_limit is not None)
        # При углублении старые столбцы не должны расходовать лимит новой итерации.
        routes = {} if fresh_limit else pool
        excluded = enumerate_routes(v, routes, prices, tails[key], target + margin,
                                    cap, fresh_limit or 8000, deadline)
        if fresh_limit and routes:
            found = True
            for r in routes.values():
                insert(pool, r)
        known = min((reduced(r, prices) for r in pool.values()), default=0)
        bound = min(0, known, excluded)
        bounds.append(bound)
        missing.append(excluded - bound)
    return bounds, min(missing), found


def combine(vehicles, pools, demand, prices, bounds, budget, chosen, deadline):
    """Точный подбор планов для малого парка. Биты индекса соответствуют маршрутам."""
    shared = sum(1 << i for i, d in enumerate(demand) if d == 2)
    required = sum(1 << i for i, d in enumerate(demand) if DROP - d * prices[i] >= budget)
    groups = []
    for k in sorted(range(len(pools)), key=lambda j: len(pools[j])):
        plans = sorted([*pools[k].values(), vehicles[k].empty], key=lambda r: reduced(r, prices))
        index = [0] * len(demand)
        for j, r in enumerate(plans):
            for i in bits(r.mask):
                index[i] |= 1 << j
        groups.append((k, plans, index, [reduced(r, prices) - bounds[k] for r in plans]))

    best = objective(chosen, demand)
    floor = best - budget

    def search(depth, selected, once, twice, spent):
        nonlocal best, chosen
        if process_time() > deadline:
            raise TimeoutError
        k, plans, index, costs = groups[depth]
        available = (1 << len(plans)) - 1
        for i in bits((once & ~shared) | twice):
            available &= ~index[i]
        last = depth + 1 == len(groups)
        if last:
            if required & shared & ~once:
                return
            for i in bits((required & ~once) | (once & shared & ~twice)):
                available &= index[i]
        while available:
            j = (available & -available).bit_length() - 1
            if spent + costs[j] >= best - floor:
                break
            available &= available - 1
            r = plans[j]
            if last:
                if r.mask & shared & ~once:
                    continue
                candidate = selected + [(k, r)]
                score = objective(candidate, demand)
                if score < best:
                    best, chosen = score, candidate
            else:
                search(depth + 1, selected + [(k, r)], once | r.mask, twice | (once & r.mask),
                       spent + costs[j])

    try:
        search(0, [], 0, 0, 0)
    except TimeoutError:
        return chosen, floor
    return chosen, best


def certify(vehicles, pools, demand, chosen, prices, deadline):
    """Находим минимумы приведённой стоимости, затем проверяем остаточный разрыв."""
    from warehouse import prepare, search, decode

    ub = objective(chosen, demand)
    small = len(vehicles) <= 2
    stages = [(4, .003, 20)] if small else [(12, .25, 30), (6, .04, 22)]
    paths = np.empty((4000, len(demand) + 1), np.int16)
    lb, best = 0, None
    for step, alpha, rounds in stages:
        if best:
            prices = best[0]
        seen = set()
        for it in range(rounds):
            if process_time() >= deadline or tuple(prices) in seen:
                break
            seen.add(tuple(prices))
            data, tables = prepare(vehicles[0], prices, step)
            bounds = []
            for v, pool in zip(vehicles, pools):
                if process_time() >= deadline:
                    break
                bound = min(0, min(reduced(r, prices) for r in pool.values()))
                cap = 2_000_000 if small else 250_000
                count = search(data, tables, step, v.start, v.finish, bound, cap, paths, True)
                if count < 0:
                    break
                for path in paths[:count]:
                    r = v.build(decode(path.tolist()))
                    insert(pool, r)
                    bound = min(bound, reduced(r, prices))
                bounds.append(bound)
            # Неполный перебор не даёт нового сертификата.
            if len(bounds) != len(vehicles):
                break
            value = sum(p * d for p, d in zip(prices, demand)) + sum(bounds)
            if value > lb:
                lb, best = value, (prices, bounds)
            if lb >= ub:
                return chosen, lb
            rate = .001 if step == 6 and it >= 8 else alpha
            nxt, _ = master(pools, demand, center=prices, alpha=rate)
            if nxt == prices and step == 6:
                nxt, _ = master(pools, demand, center=prices, alpha=.00001)
            prices = nxt

    if small or not best or process_time() >= deadline:
        return chosen, lb
    return close_gap(vehicles, demand, chosen, *best, lb, deadline)


def close_gap(vehicles, demand, chosen, prices, bounds, floor, deadline):
    """Проверяем все варианты дешевле порога через целочисленный поток."""
    from warehouse import prepare, search, add_trips, flow

    ub, lb = objective(chosen, demand), floor
    step = 4
    data, tables = prepare(vehicles[0], prices, step)
    paths = np.empty((400000, len(demand) + 1), np.int16)
    # Сначала ищем хороший план на коротком списке, затем покрываем весь разрыв.
    for preliminary in (True, False):
        gap = min(10_000_000, ub - floor) if preliminary else ub - floor
        trips = {}
        for v, m in zip(vehicles, bounds):
            if process_time() >= deadline:
                return chosen, lb
            count = search(data, tables, step, v.start, v.finish, m + gap, 1_800_000, paths, False)
            if count < 0:
                return chosen, lb
            if count:
                add_trips(v, paths[:count], trips)
        if not trips or process_time() >= deadline:
            break
        until = min(deadline, process_time() + 40) if preliminary else deadline
        candidate, lower = flow(vehicles, demand, trips, prices, gap, until)
        lb = max(lb, min(floor + gap, lower))
        score = objective(candidate, demand)
        if score < ub:
            chosen, ub = candidate, score
        if lb >= ub:
            break
    return chosen, lb


def warehouse_search(vehicles, pools, demand, deadline):
    """Сглаживаем цены после каждого пополнения набора маршрутов."""
    small = len(vehicles) <= 2
    prices = [DROP // d for d in demand]
    rates = (250000, -250000, 450000, 0, -500000) if small else (250000, 75000, 450000, 0, 180000)
    for it in range(35 if small else 75):
        if process_time() >= deadline - 90:
            break
        width = (150 if it < 10 else 600) if small else (45 if it < 30 else 125)
        for k, r in fleet_beam(vehicles, demand, prices, width, rates[it % 5], 40 if small else 10):
            insert(pools[k], r)
        dual, _ = master(pools, demand)
        prices = [(3 * x + 7 * y) // 10 for x, y in zip(prices, dual)]
        if (it + 1) % (3 if small else 15) == 0:
            pools = shortlist(pools, dual, 350 if small else 180)

    initial = pools if small else shortlist(pools, prices, 40)
    chosen, _ = master(initial, demand, True, 6 if small else 2)
    return certify(vehicles, pools, demand, chosen, prices, deadline)


def route_search(vehicles, pools, demand, deadline):
    """Генерация маршрутов, затем уточнение цен и границ на тех же пулах."""
    n = len(demand)
    prices = [DROP // d for d in demand]
    mu = [0] * len(vehicles)
    for _ in range(12):
        if process_time() >= deadline:
            break
        changed = False
        for v, pool, target in zip(vehicles, pools, mu):
            changed |= beam(v, pool, prices, target, 12 if n <= 30 else 10)
        prices, mu = master(pools, demand)
        if not changed:
            break

    chosen, _ = master(shortlist(pools, prices, max(20, n)), demand, True, 3)
    ub = objective(chosen, demand)
    direct = direct_prices(vehicles, demand)
    lb = sum(p * d for p, d in zip(direct, demand))

    # Первый проход дешевле, второй использует более точные оценки продолжения.
    for deep, rounds in ((False, 5), (True, 8)):
        if deep:
            if lb >= ub or process_time() >= deadline:
                break
            chosen = refine(vehicles, chosen, demand, prices, deadline)
            ub = objective(chosen, demand)
            for k, r in chosen:
                insert(pools[k], r)
            prices, _ = master(pools, demand)
            pools = shortlist(pools, prices, 400)
        for it in range(rounds):
            if lb >= ub or process_time() >= deadline:
                return chosen, lb
            if deep:
                for k, r in chosen:
                    insert(pools[k], r)
            if deep or it:
                prices, mu = master(pools, demand)
            if not deep and ub - lb > ub * 0.01:
                if it == 4:
                    break
                if it == 3 and n >= 30:
                    prices = [(p + q) // 2 for p, q in zip(prices, direct)]
            base = sum(p * d for p, d in zip(prices, demand))
            diff = ub - base - sum(mu)
            if deep:
                margin = max(100, diff + 100) if it >= 5 or diff < 25_000_000 else 100
                step, cap, limit = (5, 110_000, 35_000) if it >= 5 else (10, 35_000, 8000)
            else:
                margin = 10 if n > 14 and not it else max(10, diff + 10)
                step, cap, limit = 20, 5000 if n <= 25 else 800, None
                if it >= 3 and ub - lb <= ub * 0.01:
                    cap = 15_000

            result = price_routes(vehicles, pools, prices, mu, margin, step, cap, deadline, limit)
            if result is None:
                return chosen, lb
            bounds, omitted, fresh = result
            full = base + sum(bounds)
            lb = max(lb, full)
            if lb >= ub:
                return chosen, lb

            # Только эти маршруты могут войти в план дешевле ub.
            tight = [{key: r for key, r in pool.items() if reduced(r, prices) <= bound + ub - full}
                     for pool, bound in zip(pools, bounds)]
            count = sum(map(len, tight))
            ranking = master(pools, demand)[0] if deep else prices
            if deep and it >= 5 and len(vehicles) <= 4 and count > 2500 and full + omitted >= lb:
                candidate, lower = combine(vehicles, tight, demand, prices, bounds,
                                           ub - full, chosen, min(deadline, process_time() + 28))
            elif (not deep and count <= 2500) or (deep and count < 3000 and omitted > 0):
                candidate, lower = master(tight, demand, True, 8 if deep else 4)
            else:
                width = 40 + it * 10 if deep else 25 + it * 15
                candidate, _ = master(shortlist(pools, ranking, width), demand, True, 2)
                lower = 0  # Подмножество столбцов даёт только допустимый план.
            lb = max(lb, min(ub, lower, full + omitted))
            score = objective(candidate, demand)
            if score < ub:
                ub, chosen = score, candidate
            if deep:
                if not fresh or (it >= 6 and full + omitted <= lb and diff < 5_000_000):
                    break
                pools = shortlist(pools, ranking, 800)
    return chosen, lb


def solve(data, started):
    deadline = started + 550
    orders = data["orders"]
    vehicles = [Vehicle(c, orders, data["matrices"]) for c in data["couriers"]]
    demand = [1 + o["oversize"] for o in orders]
    if not vehicles or not orders:
        return serialize(data, vehicles, []), len(orders) * DROP, len(orders) * DROP
    check_structure(orders, vehicles)
    n = len(orders)
    pools = [{} for v in vehicles]
    for v, pool in zip(vehicles, pools):
        for r in v.extend(v.empty):
            insert(pool, r)
    # При складской погрузке и одинаковом транспорте поездки можно
    # перераспределять между курьерами, сохраняя вместимость и время в пути.
    v = vehicles[0]
    if (36 < n <= 63 and not any(v.pick) and len(v.allowed) == n
            and all((u.kind, u.max_w, u.max_v) == (v.kind, v.max_w, v.max_v) for u in vehicles)
            and all(a <= b for a, b in zip(v.window, v.ready))
            and all(t >= 25 for j, row in enumerate(v.time) for k, t in enumerate(row) if j != k)):
        chosen, lb = warehouse_search(vehicles, pools, demand, deadline)
    else:
        chosen, lb = route_search(vehicles, pools, demand, deadline)
    return serialize(data, vehicles, chosen), objective(chosen, demand), lb


def serialize(data, vehicles, chosen):
    orders = data["orders"]
    ids = [order["id"] for order in orders]
    trips, pairs = [], {}
    for k, r in chosen:
        courier_id = vehicles[k].id
        for trip in r.trips:
            actions = [f"P{ids[j]}" for j in trip if not orders[j]["pickup_node"]]
            for j in trip:
                if orders[j]["pickup_node"]:
                    actions.append(f"P{ids[j]}")
                actions.append(f"D{ids[j]}")
                if orders[j]["oversize"]:
                    pairs.setdefault(ids[j], []).append(courier_id)
            trips.append({"courier_id": courier_id, "actions": actions})
    oversize = [{"order_id": i, "couriers": couriers} for i, couriers in pairs.items()]
    return {"instance_id": data["instance_id"], "trips": trips, "oversize": oversize}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instances_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    files = sorted(args.instances_dir.glob("*.json"))
    if not files:
        parser.error(f"No instances in {args.instances_dir}")
    output = args.out_dir / "solutions"
    output.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "report.csv").open("w", newline="", encoding="utf-8") as file:
        report = csv.writer(file, lineterminator="\n")
        report.writerow(["instance", "ub", "lb", "gap", "time_seconds"])
        for path in files:
            started = process_time()
            data = json.loads(path.read_bytes())
            name = data["instance_id"]
            solution, ub, lb = solve(data, started)
            if not 0 <= lb <= ub:
                raise ArithmeticError(f"Invalid bounds for {name}")
            (output / f"{name}_sol.json").write_text(
                json.dumps(solution, indent=2) + "\n", encoding="utf-8"
            )
            gap = (ub - lb) / max(1000, abs(ub))
            elapsed = process_time() - started
            report.writerow([name, ub / 1000, lb / 1000, gap, f"{elapsed:.6f}"])
            file.flush()
            print(f"{name}  UB={ub/1000}  LB={lb/1000}  gap={gap:.4%}  CPU={elapsed:.3f}s")


if __name__ == "__main__":
    main()
