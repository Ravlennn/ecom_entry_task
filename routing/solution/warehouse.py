"""Перебор складских маршрутов в тысячных долях стоимости."""

from time import process_time

import numpy as np
from highspy import Highs, HighsVarType, SolutionStatus, kHighsInf
from numba import njit

from routes import DROP, fine


penalty = njit(fine)


@njit
def potential(dt, cost, demand, due, prices, ready, epochs, edges, step, horizon):
    # Релаксация. В пределах поездки доступны только заказы, готовые при выезде.
    n = len(prices)
    # После горизонта штраф каждого следующего заказа покрывает его цену.
    size = horizon // step + 1
    shape = (size + 1, n, len(epochs))
    best = np.zeros(shape, np.int64)
    second = np.zeros(shape, np.int64)
    first = np.full(shape, -1, np.int16)
    depot = np.zeros(size + 1, np.int64)
    for t in range(size - 1, -1, -1):
        e = np.searchsorted(epochs, t, 'right') - 1
        val = min(0, depot[t + 1])
        for i in range(n + 1):
            if i < n:
                r = min(size, t + dt[i, n] // step)
                best[t, i, :e + 1] = cost[i, n] + depot[r]
                second[t, i, :e + 1] = 10**15
            for j in range(n):
                if not edges[i, j] or ready[j] > e:
                    continue
                arrival = t * step + dt[i, j]
                add = cost[i, j] + penalty(arrival - due[j]) // demand[j] - prices[j]
                u = min(size, arrival // step)
                if i == n:
                    val = min(val, add + best[u, j, e])
                    continue
                for a in range(ready[j], e + 1):
                    q = add + (second[u, j, a] if first[u, j, a] == i else best[u, j, a])
                    if q < best[t, i, a]:
                        second[t, i, a] = best[t, i, a]
                        best[t, i, a] = q
                        first[t, i, a] = j
                    elif q < second[t, i, a]:
                        second[t, i, a] = q
        depot[t] = val
    return best, second, first, depot


@njit
def search(data, tables, step, start, finish, limit, cap, paths, minimize=True):
    """Возвращает найденные пути или -1 при остановке до окончания перебора."""
    dt, cost, demand, due, prices, ready, epochs, edges, weight, volume, max_w, max_v = data
    best, second, first, depot = tables
    size = len(depot) - 1
    n = len(prices)
    # В стеке по строке на глубину: время, узел, посещённые заказы, стоимость,
    # вес, объём, выезд, следующий переход, нужен ли заказ с готовностью в момент выезда.
    state = np.zeros((n + 1, 9), np.int64)
    state[0, 0] = start
    state[0, 1] = n
    seq = np.zeros(n, np.int64)
    buckets = epochs // step
    group = np.searchsorted(buckets, np.arange(finish // step + 1), 'right') - 1
    last = np.searchsorted(epochs, np.arange(finish + 1), 'right') - 1
    depth = 0
    found = 0
    nodes = 0
    while depth >= 0:
        t, i, mask, score, w, v, depart, pos, missing = state[depth]
        if pos == 0:
            nodes += 1
            if nodes > cap:
                return -1
            if i < n and not missing and score + cost[i, n] < limit:
                if found == len(paths):
                    return -1
                paths[found, 0] = depth
                paths[found, 1:depth + 1] = seq[:depth]
                found += 1
                if minimize:
                    limit = score + cost[i, n]
        if depth == n:
            depth -= 1
            continue
        if i == n or pos >= n:
            # При возврате можно отложить выезд до готовности любого заказа.
            back = t + dt[i, n]
            e0 = last[back]
            h = pos if i == n else pos - n
            e = e0 + h // n
            if missing or e >= len(epochs) or score + cost[i, n] + depot[min(size, back // step)] >= limit:
                depth -= 1
                continue
            j = h % n
            if j == 0 and h > 0 and epochs[e] > finish:
                depth -= 1
                continue
            origin = n
            leave = max(back, epochs[e])
            now = leave
            base = score + cost[i, n] + (leave - back) * 500
            # В полном списке оставляем только канонические выезды. При поиске
            # минимума лишнее ожидание допустимо: при восстановлении оно исчезнет.
            required = not minimize and leave > back
            a, b = 0, 0
        else:
            required = missing != 0
            origin = i
            leave = depart
            now = t
            base = score
            j = pos
            a, b = w, v
        state[depth, 7] += 1
        if (mask >> j) & 1 or ready[j] > leave or not edges[origin, j]:
            continue
        if a + weight[j] > max_w or b + volume[j] > max_v:
            continue
        arrival = now + dt[origin, j]
        if arrival + dt[j, n] > finish:
            continue
        q = base + cost[origin, j] + penalty(arrival - due[j]) // demand[j] - prices[j]
        u = min(size, arrival // step)
        # Берём верхнюю границу индекса эпохи при округлении готовности вниз.
        e = group[leave // step]
        tail = second[u, j, e] if first[u, j, e] == origin else best[u, j, e]
        if q + tail >= limit:
            continue
        seq[depth] = -(j + 1) if origin == n else j + 1
        depth += 1
        state[depth, 0] = arrival
        state[depth, 1] = j
        state[depth, 2] = mask | (1 << j)
        state[depth, 3] = q
        state[depth, 4] = a + weight[j]
        state[depth, 5] = b + volume[j]
        state[depth, 6] = leave
        state[depth, 7] = 0
        state[depth, 8] = int(required and ready[j] < leave)
    return found


def prepare(v, prices, step):
    ids = v.dest + [0]
    dt = np.array(v.time, dtype=np.int64)[np.ix_(ids, ids)]
    cost = np.array(v.dist, dtype=np.int64)[np.ix_(ids, ids)] + dt * 500
    ready = np.array(v.ready, dtype=np.int64)
    epochs = np.unique(np.r_[0, ready])
    wt, vol, big = map(np.array, (v.w, v.v, v.big))
    edges = dt[:, :-1] > 0
    edges[:-1] &= ~(big[:, None] | big[None, :])
    edges[:-1] &= np.add.outer(wt, wt) <= v.max_w
    edges[:-1] &= np.add.outer(vol, vol) <= v.max_v
    demand = 1 + big
    due = np.array(v.due)
    data = dt, cost, demand, due, np.array(prices), ready, epochs, edges, wt, vol, v.max_w, v.max_v
    idx = np.searchsorted(epochs, ready)
    horizon = max(0, max(due + np.maximum(600, (np.array(prices) * demand + 5_000_000) // 110_000 + 1)))
    tables = potential(*data[:5], idx, epochs // step, edges, step, horizon)
    return data, tables


def decode(path):
    """Каждая поездка начинается с отрицательного номера первого заказа."""
    trips = []
    for value in path[1:int(path[0]) + 1]:
        if value < 0:
            trips.append([])
        trips[-1].append(abs(value) - 1)
    return trips


def add_trips(v, paths, trips):
    """Объединяем одинаковые поездки с одинаковым моментом выезда."""
    width = 1 + int(paths[:, 0].max())
    for path in paths[:, :width].tolist():
        t = v.start
        for seq in decode(path):
            start = max(t, max(v.ready[j] for j in seq))
            key = start, tuple(seq)
            if key not in trips:
                node, cost, t = 0, 0, start
                for j in seq:
                    dest = v.dest[j]
                    t += v.time[node][dest]
                    cost += fine(t - v.due[j]) + v.dist[node][dest]
                    node = dest
                t += v.time[node][0]
                trips[key] = t, cost + v.dist[node][0] + 500 * (t - start)
            else:
                t = trips[key][0]


def flow(vehicles, demand, trips, prices, gap, deadline):
    """Целочисленная модель поездок, оставшихся после отсечения."""
    starts = [u.start for u in vehicles]
    v = vehicles[0]
    n = len(demand)
    last = max(t for t, trip in trips)
    # У последней поездки важны покрытие, время выезда и полная стоимость.
    tail = {}
    regular = []
    for (t, trip), (end, cost) in trips.items():
        if end <= last or demand[trip[0]] == 2:
            regular.append((t, trip, end, cost))
        else:
            group = tail.setdefault(tuple(sorted(trip)), {})
            if t not in group or cost < group[t][2]:
                group[t] = trip, end, cost
    times = sorted(set(starts) | {t for t, trip in trips} | {end for _, _, end, _ in regular})
    index = {t: n + k for k, t in enumerate(times)}
    h = Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("random_seed", 0)
    h.setOptionValue("mip_rel_gap", 0.)
    h.setOptionValue("mip_abs_gap", 0.)
    for d in demand:
        h.addRow(d, d, 0, [], [])
    for t in times:
        h.addRow(starts.count(t), starts.count(t), 0, [], [])
    for j, d in enumerate(demand):
        h.addCol(DROP / 1000, 0, int(DROP - d * prices[j] < gap), 1, [j], [d])
    arcs = {}
    big = {}
    for t, trip, end, cost in regular:
        j = trip[0]
        if demand[j] == 2:
            cost -= fine(t + v.time[0][v.dest[j]] - v.due[j])
            big.setdefault(j, []).append((t, h.getNumCol()))
        arcs[h.getNumCol()] = t, trip, end
        h.addCol(cost / 1000, 0, demand[j], len(trip) + 2,
                 [*trip, index[t], index[end]], [1] * len(trip) + [1, -1])
    # Если хотя бы один курьер приехал поздно, учитываем соответствующую
    # прибавку к максимуму штрафов за совместную доставку.
    for j, legs in big.items():
        legs.sort()
        prev = 0
        for pos, (t, _) in enumerate(legs):
            new = fine(t + v.time[0][v.dest[j]] - v.due[j])
            h.addCol((new - prev) / 1000, 0, 1, 0, [], [])
            cols = [col for _, col in legs[pos:]]
            h.addRow(0, kHighsInf, 1 + len(cols), [h.getNumCol() - 1, *cols], [2] + [-1] * len(cols))
            prev = new
    # Двоичный выбор покрытия для последнего рейса. Время выезда
    # распределяет поток по дугам с тем же набором клиентов.
    terminal = {}
    for group in tail:
        terminal[group] = h.getNumRow()
        h.addRow(0, 0, 0, [], [])
        h.addCol(0, 0, 1, len(group) + 1, [*group, terminal[group]], [1] * len(group) + [1])
    count = h.getNumCol()
    for group, options in tail.items():
        for t, (trip, end, cost) in options.items():
            arcs[h.getNumCol()] = t, trip, end
            h.addCol(cost / 1000, 0, 1, 2, [index[t], terminal[group]], [1, -1])
    for a, b in zip(times, times[1:]):
        h.addCol(0.5 * (b - a), 0, kHighsInf, 2, [index[a], index[b]], [1, -1])
    for t in times:
        h.addCol(0, 0, kHighsInf, 1, [index[t]], [1])
    if process_time() >= deadline:
        return [], 0
    h.setOptionValue("time_limit", max(1, deadline - process_time()))
    h.changeColsIntegrality(count, range(count), [HighsVarType.kInteger] * count)
    h.run()

    if h.getInfo().primal_solution_status != SolutionStatus.kSolutionStatusFeasible:
        return [], 0
    x = h.getSolution().col_value
    selected = sorted(arc for j, arc in arcs.items() for _ in range(round(x[j])))
    if any(abs(a - round(a)) > 1e-6 for a in x):
        return [], 0
    legs = [[] for v in vehicles]
    for t, trip, end in selected:
        k = max((k for k, s in enumerate(starts) if s <= t), key=starts.__getitem__)
        starts[k] = end
        legs[k].append(trip)

    if max(starts) > min(v.finish for v in vehicles):
        return [], 0
    chosen = [(k, v.build(legs[k])) for k, v in enumerate(vehicles) if legs[k]]
    if any(r is None for _, r in chosen):
        return [], 0
    lower = h.getInfo().mip_dual_bound
    return chosen, round(lower * 1000) if np.isfinite(lower) else 0
