"""Оптимизация расписания курьеров для одного даркстора."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path
from time import process_time
from typing import NamedTuple

from highspy import Highs, HighsModelStatus, HighsVarType, kHighsInf

CPU_BUDGET = 55.0  # 5 секунд запаса на завершение поиска и запись результата


class Plan(NamedTuple):
    shifts: tuple[tuple[int, int], ...]
    slots: tuple[int, ...]
    cost: int


def daily_plans(courier, opening, weights):
    """По одной смене или пропуску на интервал, с общим лимитом на день."""
    watch = courier["is_watch"]
    newcomer = courier["is_newcomer"]
    minimum = 12 if watch else (8 if newcomer else 4)
    limit = courier["max_work_hours"]
    rate = weights["rating"] * courier["rating"] - weights["newcomer_hours"] * newcomer
    choices = []
    for window in courier["availability"]:
        left, right = window["start"], window["end"]
        duration = min(minimum, right - left)
        shifts = [
            (start, end)
            for start in range(left, right - duration + 1)
            for end in range(start + duration, min(right, start + limit) + 1)
        ]
        if not watch:
            shifts.append(None)
        choices.append(shifts)

    for combination in product(*choices):
        shifts = tuple(s for s in combination if s is not None)
        slots = tuple(h - opening for start, end in shifts for h in range(start, end))
        if len(slots) <= limit:
            yield Plan(shifts, slots, rate * len(slots))


def build_model(data):
    model = Highs()
    model.setOptionValue("output_flag", False)
    model.setOptionValue("threads", 1)
    model.setOptionValue("random_seed", 0)
    model.setOptionValue("mip_rel_gap", 0.0)
    weights = data["weights"]
    demand = data["demand"]
    for t, need in enumerate(demand):
        model.addRow(need, need, 0, [], [])
        model.addCol(weights["shortage"], 0, kHighsInf, 1, [t], [1])
        model.addCol(weights["surplus"], 0, kHighsInf, 1, [t], [-1])

    # Индекс плана в группе совпадает с номером столбца модели.
    opening = data["darkstore"]["open"]
    groups = []
    for i, courier in enumerate(data["couriers"]):
        model.addRow(1, 1, 0, [], [])
        group = {}
        for plan in daily_plans(courier, opening, weights):
            rows = (*plan.slots, len(demand) + i)
            group[model.getNumCol()] = plan
            model.addCol(plan.cost, 0, kHighsInf, len(rows), rows, [1] * len(rows))
        if not group:
            raise ValueError(f"No feasible plan for courier {courier['id']}")
        groups.append(group)
    return model, groups


def lower_bound(data, groups, dual):
    """Пересчитываем двойственную оценку целиком в целых числах."""
    w = data["weights"]
    prices = [max(-w["surplus"], min(w["shortage"], round(p))) for p in dual]
    bound = sum(p * need for p, need in zip(prices, data["demand"]))
    for group in groups:
        bound += min(p.cost - sum(prices[t] for t in p.slots) for p in group.values())
    return bound


def schedule(data, groups, values):
    """Выбор одного плана на курьера допустим и при дробном решении LP."""
    w = data["weights"]
    staff = [0] * len(data["demand"])
    shifts = []
    cost = 0
    for courier, group in zip(data["couriers"], groups):
        plan = group[max(group, key=values.__getitem__)]
        cost += plan.cost
        for t in plan.slots:
            staff[t] += 1
        for start, end in plan.shifts:
            shifts.append({"courier_id": courier["id"], "start": start, "end": end})
    for need, count in zip(data["demand"], staff):
        cost += w["shortage"] * max(need - count, 0)
        cost += w["surplus"] * max(count - need, 0)
    return cost, shifts


def solve(data, started):
    model, groups = build_model(data)
    deadline = started + CPU_BUDGET

    def optimize():
        model.setOptionValue("time_limit", max(0.0, deadline - process_time()))
        model.run()
        return model.getSolution()

    lp = optimize()
    hours = len(data["demand"])
    lb = lower_bound(data, groups, lp.row_dual[:hours] if lp.dual_valid else [0] * hours)
    values = lp.col_value if lp.value_valid else [0] * model.getNumCol()
    ub, shifts = schedule(data, groups, values)

    if ub > lb and process_time() < deadline:
        columns = range(2 * hours, model.getNumCol())
        n = len(columns)
        model.changeColsIntegrality(n, columns, [HighsVarType.kInteger] * n)
        mip = optimize()
        if mip.value_valid:
            candidate, alternative = schedule(data, groups, mip.col_value)
            if candidate < ub:
                ub, shifts = candidate, alternative
        if model.getModelStatus() == HighsModelStatus.kOptimal:
            lb = round(model.getObjectiveValue())
    if lb > ub:
        raise ArithmeticError(f"Invalid bounds for {data['instance_id']}")
    return shifts, ub, lb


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
            shifts, ub, lb = solve(data, started)
            result = {"instance_id": name, "shifts": shifts}
            (output / f"{name}_sol.json").write_text(
                json.dumps(result, indent=2) + "\n", encoding="utf-8"
            )
            gap = (ub - lb) / max(1, abs(ub))
            elapsed = process_time() - started
            report.writerow([name, ub, lb, gap, f"{elapsed:.6f}"])
            print(f"{name}  UB={ub}  LB={lb}  gap={gap:.4%}  CPU={elapsed:.3f}s")


if __name__ == "__main__":
    main()
