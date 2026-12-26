"""Перебор допустимых последовательностей доставок. Стоимость в тысячных долях."""

from typing import NamedTuple

import numpy as np

DROP = 1_000_000_000


def fine(late):
    if late <= 0:
        return 0
    if late <= 600:
        return 5_000_000 + 10_000 * late
    return 110_000 * late - 5_000_000


def penalties(delay):
    """Векторная версия fine для динамического программирования."""
    return ((delay > 0) * 5_000_000 + 10_000 * np.maximum(delay, 0)
            + (delay > 600) * 50_000_000 + 100_000 * np.maximum(delay - 600, 0))


class Route(NamedTuple):
    trips: tuple
    mask: int
    end: int           # момент возврата на склад
    cost: int          # половина штрафа за каждую совместную доставку
    shared: tuple      # (заказ, полный штраф у этого курьера)
    departure: int     # выезд в последнюю поездку
    weight: int        # складские заказы последней поездки
    volume: int


class Vehicle:
    def __init__(self, courier, orders, matrices):
        self.id = courier["id"]
        self.start = courier["available_from"]
        self.finish = courier["shift_end"]
        self.empty = Route((), 0, self.start, 0, (), self.start, 0, 0)
        self.max_w = courier["capacity_weight_g"]
        self.max_v = courier["capacity_volume"]
        self.kind = courier["vehicle_type"]
        matrix = matrices[self.kind]
        self.time = matrix["durations"]
        self.dist = matrix["distances"]
        self.dest = [o["delivery_node"] for o in orders]
        self.pick = [o["pickup_node"] for o in orders]
        self.ready = [o["pickup_tw_from"] for o in orders]
        self.close = [o["pickup_tw_to"] for o in orders]
        self.due = [o["tw_to"] for o in orders]
        self.window = [o["tw_from"] for o in orders]
        self.big = [o["oversize"] for o in orders]
        self.w = [(o["weight_g"] + b) // (1 + b) for o, b in zip(orders, self.big)]
        self.v = [(o["volume"] + b) // (1 + b) for o, b in zip(orders, self.big)]
        self.allowed = []
        for j, o in enumerate(orders):
            if o["area"] == "REGION" and self.kind != "CAR":
                continue
            fits = self.w[j] <= self.max_w and self.v[j] <= self.max_v
            if self.big[j] and not fits and o["weight_g"] // 2 <= self.max_w and o["volume"] // 2 <= self.max_v:
                raise ValueError("Asymmetric eligibility of oversize halves")
            if fits:
                self.allowed.append(j)

    def build(self, trips):
        """Пересчитать заданную последовательность с точными временами и загрузкой."""
        route = self.empty
        for trip in trips:
            length = len(route.trips) + 1
            for j in trip:
                route = next((r for r in self.extend(route, [j]) if len(r.trips) == length), None)
                if route is None:
                    return None
        return route

    def extend(self, r, choices=None):
        """Добавить клиента в конец текущей поездки или открыть следующую."""
        last = r.trips[-1] if r.trips else ()
        prev = self.dest[last[-1]] if last else 0
        time, dist = self.time, self.dist
        now = r.end - time[prev][0]
        partial = r.cost - time[prev][0] * 500 - dist[prev][0]
        can_extend = last and not self.big[last[-1]]
        has_agent = any(self.pick[i] for i in last)
        for j in self.allowed if choices is None else choices:
            bit = 1 << j
            if r.mask & bit:
                continue
            a, b = self.pick[j], self.dest[j]
            ready = self.ready[j]
            w, v = self.w[j], self.v[j]
            # Отдельная поездка. Для совместки это единственный вариант.
            start = max(r.end, ready) if not a else r.end
            arrival = start + time[0][a]
            if not a or arrival <= self.close[j]:
                delivery = max(arrival, ready) + time[a][b]
                end = max(delivery, self.window[j]) + time[b][0]
                if end <= self.finish:
                    penalty = fine(delivery - self.due[j])
                    shared = r.shared
                    if self.big[j]:
                        shared += ((j, penalty),)
                        penalty //= 2
                    cost = r.cost + penalty + 500 * (end - r.end) + dist[0][a] + dist[a][b] + dist[b][0]
                    yield Route(r.trips + ((j,),), r.mask | bit, end, cost, shared, start,
                                0 if a else w, 0 if a else v)
            if not can_extend or self.big[j]:
                continue
            if not a and (r.weight + w > self.max_w or r.volume + v > self.max_v):
                continue
            trip = last + (j,)
            if not a and (ready > r.departure or has_agent):
                # Новая погрузка может задержать весь рейс или перегрузить его у агента.
                updated = self.replay(r, trip, max(r.departure, ready), r.weight + w, r.volume + v)
                if updated:
                    yield updated
                continue
            if a:
                arrival = now + time[prev][a]
                if arrival > self.close[j]:
                    continue
                delivery = max(arrival, ready) + time[a][b]
                distance = dist[prev][a] + dist[a][b]
            else:
                delivery = now + time[prev][b]
                distance = dist[prev][b]
            end = max(delivery, self.window[j]) + time[b][0]
            if end <= self.finish:
                cost = partial + fine(delivery - self.due[j]) + (end - now) * 500 + distance + dist[b][0]
                yield Route(r.trips[:-1] + (trip,), r.mask | bit, end, cost, r.shared, r.departure,
                            r.weight if a else r.weight + w, r.volume if a else r.volume + v)

    def replay(self, route, trip, start, weight, volume):
        def simulate(seq, departure, w, v):
            node, t, cost = 0, departure, 0
            for i in seq:
                a, b = self.pick[i], self.dest[i]
                if a:
                    t += self.time[node][a]
                    if t > self.close[i] or w + self.w[i] > self.max_w or v + self.v[i] > self.max_v:
                        return None
                    t = max(t, self.ready[i])
                    cost += self.dist[node][a]
                    node = a
                else:
                    w -= self.w[i]
                    v -= self.v[i]
                t += self.time[node][b]
                cost += self.dist[node][b] + fine(t - self.due[i])
                t = max(t, self.window[i])
                node = b
            return t + self.time[node][0], cost + self.dist[node][0]

        result = simulate(trip, start, weight, volume)
        if result is None or result[0] > self.finish:
            return None
        end, new_cost = result
        _, old_cost = simulate(trip[:-1], route.departure, route.weight, route.volume)
        cost = route.cost + (end - route.end) * 500 + new_cost - old_cost
        return Route(route.trips[:-1] + (trip,), route.mask | (1 << trip[-1]), end, cost,
                     route.shared, start, weight, volume)


def tail_bounds(v, prices, step, strong=False):
    """DP по времени, узлу и использованной вместимости. Повторные визиты разрешены."""
    ids = v.allowed
    n = len(ids)
    if not n:
        return {}
    # Укрупняем единицы объёма, округляя потребление вниз. Объём агента можно
    # игнорировать, поскольку заказ сразу выгружается. Через склад груз сбрасывается.
    unit = max(1, v.max_v // 10) if n < 36 else v.max_v + 1
    if strong and n <= 35:
        unit = max(1, v.max_v // 24)
    capacity = v.max_v // unit
    load = np.array([0 if v.pick[j] else v.v[j] // unit for j in ids])
    used = np.arange(capacity + 1) + load[:, None]
    nodes = [0] + [v.dest[j] for j in ids]
    duration = np.empty((n + 1, n), dtype=np.int64)
    distance = np.empty_like(duration)
    earliest = []
    for col, j in enumerate(ids):
        a, b = v.pick[j], v.dest[j]
        earliest.append(v.ready[j] + v.time[a][b])
        for row, u in enumerate(nodes):
            stop = a or b
            dt = v.time[u][stop] + (v.time[a][b] if a else 0)
            if row and (u == b or v.big[j] or v.big[ids[row - 1]]):
                dt = v.finish + 1
            duration[row, col] = dt
            distance[row, col] = v.dist[u][stop] + (v.dist[a][b] if a else 0)

    # После 10 000 с опоздания штраф превосходит цену даже при делении пополам.
    horizon = min(v.finish, max(0, max(v.due[j] for j in ids) + 10_000))
    returns = np.array([v.time[b][0] for b in nodes[1:]])
    back = returns * 500 + np.array([v.dist[b][0] for b in nodes[1:]])
    shortest = int(min(duration.min(), returns.min()))
    if shortest <= 0:
        raise ValueError("Expected positive travel times")
    step = min(step, shortest)
    block = min(128, shortest // step)
    size = horizon // step + 1
    dp = np.zeros((size + 1, n + 1, capacity + 1), dtype=np.int64)
    if strong:
        alternate = np.zeros_like(dp)
        first = np.zeros(dp.shape, dtype=np.int16)
        sources = np.arange(n + 1)[:, None, None]
    due = np.array([v.due[j] for j in ids])
    divisor = np.array([1 + v.big[j] for j in ids])
    move = 500 * duration + distance - np.array([prices[j] for j in ids])
    rows = np.arange(1, n + 1)[:, None]
    if strong:
        # При продолжении рейса заказ j уже должен быть загружен на складе.
        # Кроме готовности j учитываем и путь от склада к предыдущему клиенту.
        ready = np.array([0 if v.pick[j] else v.ready[j] for j in ids])
        pickup = np.array([v.time[0][u] for u in nodes])[:, None] + ready
        prev_due = due[:, None]
    # Каждый переход ведёт в более поздний блок. Внутри блока считаем все узлы разом.
    for end in range(size, 0, -block):
        begin = max(0, end - block)
        t = np.arange(begin, end, dtype=np.int64)[:, None, None] * step
        arrival = np.maximum(t + duration, earliest)
        if strong:
            arrival = np.maximum(arrival, pickup + duration)
        penalty = penalties(arrival - due)
        future = np.minimum(arrival // step, size)
        lookup = (future[..., None], rows, np.minimum(used, capacity))
        options = dp[lookup]
        if strong:
            # Для перехода u → v исключаем немедленный возврат v → u.
            # Если лучший следующий клиент уже посещён, берём второй минимум.
            backward = (first[lookup] == sources) & (sources != 0)
            options[backward] = alternate[lookup][backward]
        options += (move + penalty // divisor)[..., None]
        if strong and ready.max() > 0:
            # При более позднем выезде штраф предыдущего клиента также возрастёт.
            extra = penalties(pickup[1:] - prev_due) - penalties(t + step - prev_due)
            options[:, 1:] += np.maximum(extra, 0)[..., None]
        options[arrival + returns > v.finish] = 10**15
        options[:, :, used > capacity] = 10**15
        best = options.min(axis=2)
        depot = np.minimum((t[:, 0] + returns) // step, size)
        reload_cost = back + dp[depot, 0, 0]
        dp[begin:end, 1:] = np.minimum(best[:, 1:], reload_cost[..., None])
        dp[begin:end, 0, 0] = np.minimum(best[:, 0, 0], 0)
        if strong:
            nxt = options.argmin(axis=2)
            first[begin:end] = nxt + 1
            np.put_along_axis(options, nxt[:, :, None, :], 10**15, axis=2)
            alternate[begin:end, 1:] = np.minimum(options[:, 1:].min(axis=2), reload_cost[..., None])
    return {u: (step, unit, dp[:, i].tolist()) for i, u in enumerate(nodes) if i}


def fleet_beam(vehicles, demand, prices, width, urgency, keep=10):
    """Сравниваем продление и новую поездку сразу для всех курьеров и заказов."""
    v = vehicles[0]
    n = len(demand)
    m = len(vehicles)
    ids = v.dest + [0]
    dt = np.array(v.time)[np.ix_(ids, ids)]
    dist = np.array(v.dist)[np.ix_(ids, ids)]
    ready, due, big = map(np.array, (v.ready, v.due, v.big))
    weight, volume = map(np.array, (v.w, v.v))
    bits = 1 << np.arange(n, dtype=np.int64)
    end = np.array([u.start for u in vehicles])[:, None]
    finish = np.array([u.finish for u in vehicles])[:, None, None]
    last = np.full((m, 1), n)
    mask = w = vol = count = score = np.zeros_like(last)
    departure = end
    history = []
    batch = np.arange(m)[:, None]
    options = [[] for _ in vehicles]
    if m <= 2:
        tail = tail_bounds(v, prices, 16, True)
        future = np.array([tail[u][2] for u in v.dest])[:, :, 0]
    # Размерности — курьер, частичный маршрут, кандидат на добавление.
    for depth in range(n):
        old = end - dt[last, n]
        start = np.maximum(end[:, :, None], ready)
        new = start + dt[n, :n]
        wait = np.maximum(0, ready - departure[:, :, None])
        more = old[:, :, None] + wait + dt[last, :n]
        invalid = ((mask[:, :, None] & bits) != 0) | (score[:, :, None] >= 10**14)
        extra = (new - end[:, :, None]) * 500 + dist[n, :n]
        cost = score[:, :, None] + extra + penalties(new - due) // demand
        cost += dt[:n, n] * 500 + dist[:n, n] - prices
        cost[invalid | (new + dt[:n, n] > finish)] = 10**15
        extend = score[:, :, None] - (500 * dt[last, n] + dist[last, n])[:, :, None]
        extend = extend + (more - old[:, :, None]) * 500 + dist[last, :n]
        # Для ранжирования оцениваем задержку предыдущих клиентов по максимальной
        # ставке. Точную стоимость пересчитываем через Vehicle.extend ниже.
        extend += wait * count[:, :, None] * 110000 + penalties(more - due)
        extend += dt[:n, n] * 500 + dist[:n, n] - prices
        extend[invalid | big | np.r_[big, True][last][:, :, None] |
               (w[:, :, None] + weight > v.max_w) | (vol[:, :, None] + volume > v.max_v) |
               (more + dt[:n, n] > finish)] = 10**15
        use = extend + urgency * more < cost + urgency * new
        total = np.where(use, extend, cost)
        arrival = np.where(use, more, new)
        if m <= 2:
            dtp = future[np.arange(n), np.minimum(arrival // 16, future.shape[1] - 1)]
            rank = (total + dtp - (dt[:n, n] * 500 + dist[:n, n]) + urgency * arrival // 10).reshape(m, -1)
        else:
            rank = (total + urgency * (arrival + dt[:n, n])).reshape(m, -1)
        size = min(width, rank.shape[1])
        idx = np.argpartition(rank, size - 1, axis=1)[:, :size]
        parent, j = divmod(idx, n)
        cont = use[batch, parent, j]
        score = total[batch, parent, j]
        if score.min() >= 10**14:
            break
        end = arrival[batch, parent, j] + dt[j, n]
        departure = np.where(cont, np.maximum(departure[batch, parent], ready[j]), start[batch, parent, j])
        mask = mask[batch, parent] | bits[j]
        w = np.where(cont, w[batch, parent], 0) + weight[j]
        vol = np.where(cont, vol[batch, parent], 0) + volume[j]
        count = np.where(cont, count[batch, parent], 0) + 1
        last = j
        history.append((parent, j, cont))
        for k, row in enumerate(score):
            for col in row.argsort()[:keep]:
                if row[col] < 0:
                    options[k].append((int(row[col]), depth, col, int(mask[k, col])))
    for k, v in enumerate(vehicles):
        seen = set()
        for _, depth, col, key in sorted(options[k]):
            if key in seen:
                continue
            seen.add(key)
            trips = [[]]
            for parent, j, cont in reversed(history[:depth + 1]):
                trips[-1].append(int(j[k, col]))
                if not cont[k, col]:
                    trips.append([])
                col = parent[k, col]
            route = v.build(reversed(trip) for trip in reversed(trips) if trip)
            if route is not None:
                yield k, route
            if len(seen) >= keep * 2:
                break
