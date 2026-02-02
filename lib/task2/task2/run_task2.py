from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TASK2_DIR = Path(__file__).resolve().parent

# === 数据源：严格限定三份 CSV ===
FAN_VOTES_PATH = ROOT / "task1" / "Fan_Votes_Stats.csv"
WEEK_PANEL2_PATH = ROOT / "ms_data(1)" / "ms_data" / "week_panel2.csv"
MODEL_CC_PATH = ROOT / "task1" / "Model_Certainty_Consistency.csv"
NAME_MAP_PATH = TASK2_DIR / "contestant_name_mapping.csv"
RAW_DATA_PATH = ROOT / "ms_data(1)" / "ms_data" / "2026_MCM_Problem_C_Data.csv"

MethodType = Literal["Percentage", "Rank"]


@dataclass(frozen=True)
class WeekData:
    season: int
    week: int
    contestants: np.ndarray  # shape (n,)
    s_raw: np.ndarray  # shape (n,)
    s_norm: np.ndarray  # shape (n,)
    v_hat: np.ndarray  # shape (n,)
    r_s: np.ndarray  # shape (n,), 1..N
    r_v: np.ndarray  # shape (n,), 1..N
    p_s: np.ndarray  # shape (n,)
    p_v: np.ndarray  # shape (n,)


# =====================
# Step 1. 数据准备
# =====================

def _rank_desc(values: np.ndarray) -> np.ndarray:
    # 1.2 序数映射：降序排名（method=min 保持整数名次）
    return pd.Series(values).rank(ascending=False, method="min").to_numpy(dtype=int)


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = x.astype(float)
    y = y.astype(float)
    x = x - np.mean(x)
    y = y - np.mean(y)
    denom = np.sqrt(np.sum(x * x)) * np.sqrt(np.sum(y * y))
    if denom == 0:
        return float("nan")
    return float(np.sum(x * y) / denom)


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    # 用 Spearman 相关衡量排名一致性（对 rank 序列做 Pearson 相关）
    return _pearson(a, b)


def _build_name_map() -> tuple[dict[str, str], list[str]]:
    issues: list[str] = []
    if NAME_MAP_PATH.exists():
        m = pd.read_csv(NAME_MAP_PATH)
        if {"contestant_id", "celebrity_name"}.issubset(set(m.columns)):
            name_map = dict(zip(m["contestant_id"].astype(str), m["celebrity_name"].astype(str)))
            return name_map, issues
        issues.append("contestant_name_mapping.csv 缺少必要列（contestant_id, celebrity_name）。")
    # 若缺少显式映射表，则按 data_.ipynb 规则从原始数据构造
    if RAW_DATA_PATH.exists():
        raw = pd.read_csv(RAW_DATA_PATH)
        raw.columns = (
            raw.columns
            .str.strip()
            .str.lower()
            .str.replace('/', '_', regex=False)
        )
        if {"season", "celebrity_name"}.issubset(set(raw.columns)):
            raw = raw.copy()
            raw["row_in_season"] = raw.groupby("season").cumcount()
            raw["contestant_id"] = (
                "S" + raw["season"].astype(str) + "_R" + raw["row_in_season"].astype(str)
            )
            mapping = (
                raw[["contestant_id", "celebrity_name"]]
                .dropna()
                .drop_duplicates()
            )
            mapping.to_csv(NAME_MAP_PATH, index=False)
            name_map = dict(zip(mapping["contestant_id"], mapping["celebrity_name"]))
            issues.append("已从 2026_MCM_Problem_C_Data.csv 生成 contestant_name_mapping.csv。")
            return name_map, issues
        issues.append("原始数据缺少 season 或 celebrity_name，无法生成姓名映射。")
    else:
        issues.append("未找到 2026_MCM_Problem_C_Data.csv，无法生成姓名映射。")
    return {}, issues


def load_data() -> tuple[list[WeekData], dict[str, str], list[str]]:
    issues: list[str] = []

    if not FAN_VOTES_PATH.exists():
        raise FileNotFoundError(f"Missing: {FAN_VOTES_PATH}")
    if not WEEK_PANEL2_PATH.exists():
        raise FileNotFoundError(f"Missing: {WEEK_PANEL2_PATH}")
    if not MODEL_CC_PATH.exists():
        raise FileNotFoundError(f"Missing: {MODEL_CC_PATH}")

    fan = pd.read_csv(FAN_VOTES_PATH)
    wp2 = pd.read_csv(WEEK_PANEL2_PATH)
    cc = pd.read_csv(MODEL_CC_PATH)

    # 1.1 输入数据：S_raw 来自 week_panel2；V_hat 来自 Fan_Votes_Stats
    wp2 = wp2[["contestant_id", "season", "week", "judge_sum", "active"]].copy()
    wp2 = wp2[wp2["active"] == 1]

    fan = fan[["Season", "Week", "Contestant", "Estimated_V"]].copy()
    fan = fan.rename(columns={"Season": "season", "Week": "week", "Contestant": "contestant_id"})

    # 以 Task1 输出周次作为有效周次（与 V_hat 可用性一致）
    valid_weeks = cc[["Season", "Week"]].drop_duplicates()
    valid_weeks = valid_weeks.rename(columns={"Season": "season", "Week": "week"})

    merged = wp2.merge(valid_weeks, on=["season", "week"], how="inner")
    merged = merged.merge(fan, on=["season", "week", "contestant_id"], how="inner")

    weeks: list[WeekData] = []

    for (season, week), g in merged.groupby(["season", "week"], sort=True):
        contestants = g["contestant_id"].astype(str).to_numpy()
        s_raw = g["judge_sum"].to_numpy(dtype=float)
        v_hat = g["Estimated_V"].to_numpy(dtype=float)

        # 1.1 评分占比化（S_norm）
        s_sum = float(np.sum(s_raw))
        if s_sum <= 0:
            issues.append(f"season={season} week={week}: S_raw 总和为 0，无法归一化。")
            continue
        s_norm = s_raw / s_sum

        # 1.2 序数映射（R_S, R_V）
        r_s = _rank_desc(s_norm)
        r_v = _rank_desc(v_hat)

        # 1.3 Borda 积分重构（P_S, P_V）
        n_w = len(contestants)
        p_s = n_w - r_s + 1
        p_v = n_w - r_v + 1

        # V_hat 物理约束检查（非强制，仅记录问题）
        v_sum = float(np.sum(v_hat))
        if not np.isfinite(v_sum) or abs(v_sum - 1.0) > 1e-3:
            issues.append(f"season={season} week={week}: V_hat 求和不为 1（{v_sum:.6f}）。")

        weeks.append(
            WeekData(
                season=int(season),
                week=int(week),
                contestants=contestants,
                s_raw=s_raw,
                s_norm=s_norm,
                v_hat=v_hat,
                r_s=r_s,
                r_v=r_v,
                p_s=p_s,
                p_v=p_v,
            )
        )

    name_map, map_issues = _build_name_map()
    issues.extend(map_issues)
    if not name_map:
        issues.append("提示：contestant_id → 真实姓名 映射表不可用，争议案例将以 contestant_id 输出。")
    issues.append("提示：未提供题目要求的“指定争议案例名单”，当前仅按 Ω 阈值自动筛选高争议样本。")

    return weeks, name_map, issues


def factual_method(season: int) -> MethodType:
    # 与题面赛制一致：S1-2 与 S28-34 为排名法，其余为百分比法
    return "Rank" if (season <= 2 or season >= 28) else "Percentage"


# =====================
# Step 2. 子任务 1：机制偏向性对比
# =====================

def compute_bias_audit(weeks: list[WeekData], alpha: float) -> pd.DataFrame:
    rows: list[dict] = []
    by_season = {}
    for w in weeks:
        by_season.setdefault(w.season, []).append(w)

    for season, wlist in sorted(by_season.items()):
        for method in ("Percentage", "Rank"):
            rho_fan_list = []
            rho_judge_list = []
            for w in wlist:
                if method == "Percentage":
                    t = alpha * w.s_norm + (1 - alpha) * w.v_hat
                    r_final = _rank_desc(t)
                else:
                    t = alpha * w.p_s + (1 - alpha) * w.p_v
                    r_final = _rank_desc(t)

                rho_fan = _spearman(r_final, w.r_v)
                rho_judge = _spearman(r_final, w.r_s)

                if np.isfinite(rho_fan):
                    rho_fan_list.append(rho_fan)
                if np.isfinite(rho_judge):
                    rho_judge_list.append(rho_judge)

            if rho_fan_list and rho_judge_list:
                corr_fan = float(np.mean(rho_fan_list))
                corr_judge = float(np.mean(rho_judge_list))
                psi = corr_fan / corr_judge if corr_judge != 0 else np.nan
            else:
                corr_fan = np.nan
                corr_judge = np.nan
                psi = np.nan

            rows.append(
                {
                    "Season_ID": season,
                    "Method_Type": method,
                    "Corr_Fan": corr_fan,
                    "Corr_Judge": corr_judge,
                    "Psi_Index": psi,
                    "Bias_Label": "Pro-Audience" if (np.isfinite(psi) and psi > 1) else "Pro-Judge",
                }
            )

    return pd.DataFrame(rows)


# =====================
# Step 3. 子任务 2：“争议”案例一致性分析
# =====================

def compute_stress_test(weeks: list[WeekData], name_map: dict[str, str], alpha: float) -> pd.DataFrame:
    rows: list[dict] = []
    forced_cases: set[tuple[int, int, str]] = set()

    for w in weeks:
        n_w = len(w.contestants)
        omega = np.abs(w.r_s - w.r_v)
        high_idx = np.where(omega > 0.5 * n_w)[0]

        for i in high_idx:
            forced_cases.add((w.season, w.week, w.contestants[i]))

        for i, cid in enumerate(w.contestants):
            if (w.season, w.week, cid) not in forced_cases:
                continue

            fm = factual_method(w.season)
            cm = "Rank" if fm == "Percentage" else "Percentage"

            if fm == "Percentage":
                t_f = alpha * w.s_norm + (1 - alpha) * w.v_hat
                r_f = _rank_desc(t_f)
                t_c = alpha * w.p_s + (1 - alpha) * w.p_v
                r_c = _rank_desc(t_c)
                factual_name = "Percentage"
                counter_name = "Rank"
            else:
                t_f = alpha * w.p_s + (1 - alpha) * w.p_v
                r_f = _rank_desc(t_f)
                t_c = alpha * w.s_norm + (1 - alpha) * w.v_hat
                r_c = _rank_desc(t_c)
                factual_name = "Rank"
                counter_name = "Percentage"

            actual_rank = int(r_f[i])
            sim_rank = int(r_c[i])
            displacement = actual_rank - sim_rank
            flipped = (actual_rank == 1) != (sim_rank == 1)

            rows.append(
                {
                    "Contestant_Name": name_map.get(cid, cid),
                    "Season_ID": w.season,
                    "Divergence_Score": int(omega[i]),
                    "Factual_Method": factual_name,
                    "Counter_Method": counter_name,
                    "Actual_Final_Rank": actual_rank,
                    "Simulated_Final_Rank": sim_rank,
                    "Rank_Displacement": displacement,
                    "Outcome_Flipped": bool(flipped),
                }
            )

    return pd.DataFrame(rows)


# =====================
# Step 4. 子任务 3：Bottom-2 影响评估
# =====================

def compute_intervention_impact(weeks: list[WeekData], alpha: float) -> pd.DataFrame:
    rows: list[dict] = []

    for w in weeks:
        method = factual_method(w.season)
        if method == "Percentage":
            t = alpha * w.s_norm + (1 - alpha) * w.v_hat
        else:
            t = alpha * w.p_s + (1 - alpha) * w.p_v

        # 识别 Bottom-2
        bottom2_idx = np.argsort(t)[:2]
        if len(bottom2_idx) < 2:
            continue

        c1, c2 = bottom2_idx[0], bottom2_idx[1]
        name1 = w.contestants[c1]
        name2 = w.contestants[c2]

        # 无干预：合成总分最低者淘汰
        eliminated_auto = name1 if t[c1] <= t[c2] else name2

        # 有干预：在 Bottom-2 中淘汰技术分更低者
        eliminated_judge = name1 if w.s_norm[c1] <= w.s_norm[c2] else name2

        tech_rank_diff = abs(int(w.r_s[c1]) - int(w.r_s[c2]))
        rescue = eliminated_auto != eliminated_judge

        rows.append(
            {
                "Season_ID": w.season,
                "Week_Num": w.week,
                "Bottom2_Candidates": f"{name1} vs {name2}",
                "Tech_Rank_Diff": tech_rank_diff,
                "Eliminated_Auto": eliminated_auto,
                "Eliminated_Judge": eliminated_judge,
                "Rescue_Action": bool(rescue),
            }
        )

    return pd.DataFrame(rows)


# =====================
# Step 5. 子任务 4：NSGA-II 多目标寻优
# =====================

@dataclass
class Individual:
    alpha: float
    method: MethodType
    intervention: bool
    f1: float | None = None
    f2: float | None = None
    rank: int | None = None
    crowding: float = 0.0


def _evaluate(ind: Individual, weeks: list[WeekData]) -> tuple[float, float]:
    # f1: 专业一致性损失
    # f2: 民意响应度损失 = 1 - rho(R_final, R_V)
    f1_sum = 0.0
    rho_list = []

    for w in weeks:
        if ind.method == "Percentage":
            t = ind.alpha * w.s_norm + (1 - ind.alpha) * w.v_hat
            r_final = _rank_desc(t)
        else:
            t = ind.alpha * w.p_s + (1 - ind.alpha) * w.p_v
            r_final = _rank_desc(t)

        if ind.intervention:
            # Bottom-2 裁决：调整最后两名的最终排序
            bottom2_idx = np.argsort(t)[:2]
            if len(bottom2_idx) == 2:
                c1, c2 = bottom2_idx[0], bottom2_idx[1]
                worse = c1 if w.s_norm[c1] <= w.s_norm[c2] else c2
                better = c2 if worse == c1 else c1
                # 仅调整 Bottom-2 的名次（worst=N, other=N-1）
                r_final = r_final.copy()
                n_w = len(r_final)
                r_final[worse] = n_w
                r_final[better] = n_w - 1

        f1_sum += float(np.sum(np.abs(r_final - w.r_s)))
        rho = _spearman(r_final, w.r_v)
        if np.isfinite(rho):
            rho_list.append(rho)

    f2 = 1.0 - float(np.mean(rho_list)) if rho_list else float("nan")
    return f1_sum, f2


def _non_dominated_sort(pop: list[Individual]) -> list[list[Individual]]:
    fronts: list[list[Individual]] = []
    S = {id(p): [] for p in pop}
    n = {id(p): 0 for p in pop}

    for p in pop:
        for q in pop:
            if p is q:
                continue
            if (p.f1 <= q.f1 and p.f2 <= q.f2) and (p.f1 < q.f1 or p.f2 < q.f2):
                S[id(p)].append(q)
            elif (q.f1 <= p.f1 and q.f2 <= p.f2) and (q.f1 < p.f1 or q.f2 < p.f2):
                n[id(p)] += 1

        if n[id(p)] == 0:
            p.rank = 1

    current_front = [p for p in pop if p.rank == 1]
    fronts.append(current_front)

    i = 0
    while fronts[i]:
        next_front = []
        for p in fronts[i]:
            for q in S[id(p)]:
                n[id(q)] -= 1
                if n[id(q)] == 0:
                    q.rank = i + 2
                    next_front.append(q)
        i += 1
        fronts.append(next_front)

    fronts.pop()  # remove last empty
    return fronts


def _crowding_distance(front: list[Individual]) -> None:
    if not front:
        return
    for p in front:
        p.crowding = 0.0

    for key in ("f1", "f2"):
        front.sort(key=lambda x: getattr(x, key))
        front[0].crowding = front[-1].crowding = float("inf")
        min_v = getattr(front[0], key)
        max_v = getattr(front[-1], key)
        if max_v == min_v:
            continue
        for i in range(1, len(front) - 1):
            prev_v = getattr(front[i - 1], key)
            next_v = getattr(front[i + 1], key)
            front[i].crowding += (next_v - prev_v) / (max_v - min_v)


def _tournament(pop: list[Individual]) -> Individual:
    a, b = np.random.choice(pop, size=2, replace=False)
    if a.rank < b.rank:
        return a
    if b.rank < a.rank:
        return b
    return a if a.crowding > b.crowding else b


def _crossover(p1: Individual, p2: Individual) -> tuple[Individual, Individual]:
    # 连续变量：alpha（SBX 简化版）
    if np.random.rand() < 0.9:
        beta = np.random.rand()
        c1_alpha = beta * p1.alpha + (1 - beta) * p2.alpha
        c2_alpha = beta * p2.alpha + (1 - beta) * p1.alpha
    else:
        c1_alpha, c2_alpha = p1.alpha, p2.alpha

    # 离散变量：method/intervention 随机继承
    c1_method = p1.method if np.random.rand() < 0.5 else p2.method
    c2_method = p2.method if np.random.rand() < 0.5 else p1.method
    c1_inter = p1.intervention if np.random.rand() < 0.5 else p2.intervention
    c2_inter = p2.intervention if np.random.rand() < 0.5 else p1.intervention

    return (
        Individual(alpha=float(np.clip(c1_alpha, 0.0, 1.0)), method=c1_method, intervention=c1_inter),
        Individual(alpha=float(np.clip(c2_alpha, 0.0, 1.0)), method=c2_method, intervention=c2_inter),
    )


def _mutate(ind: Individual, pm: float = 0.1) -> None:
    if np.random.rand() < pm:
        ind.alpha = float(np.clip(ind.alpha + np.random.normal(0, 0.05), 0.0, 1.0))
    if np.random.rand() < pm:
        ind.method = "Rank" if ind.method == "Percentage" else "Percentage"
    if np.random.rand() < pm:
        ind.intervention = not ind.intervention


def nsga2(weeks: list[WeekData], pop_size: int = 30, generations: int = 50) -> list[Individual]:
    # 初始化种群
    pop = [
        Individual(
            alpha=float(np.random.rand()),
            method="Rank" if np.random.rand() < 0.5 else "Percentage",
            intervention=bool(np.random.rand() < 0.5),
        )
        for _ in range(pop_size)
    ]

    # 评估初始种群
    for ind in pop:
        ind.f1, ind.f2 = _evaluate(ind, weeks)

    for _ in range(generations):
        fronts = _non_dominated_sort(pop)
        for f in fronts:
            _crowding_distance(f)

        # 生成子代
        offspring: list[Individual] = []
        while len(offspring) < pop_size:
            p1 = _tournament(pop)
            p2 = _tournament(pop)
            c1, c2 = _crossover(p1, p2)
            _mutate(c1)
            _mutate(c2)
            offspring.extend([c1, c2])
        offspring = offspring[:pop_size]

        # 评估子代
        for ind in offspring:
            ind.f1, ind.f2 = _evaluate(ind, weeks)

        # 合并并选择下一代
        combined = pop + offspring
        fronts = _non_dominated_sort(combined)

        new_pop: list[Individual] = []
        for f in fronts:
            _crowding_distance(f)
            if len(new_pop) + len(f) <= pop_size:
                new_pop.extend(f)
            else:
                f_sorted = sorted(f, key=lambda x: x.crowding, reverse=True)
                new_pop.extend(f_sorted[: pop_size - len(new_pop)])
                break
        pop = new_pop

    return pop


def select_knee(front: list[Individual]) -> int:
    # 选取拐点：归一化后到理想点 (min f1, min f2) 的距离最小
    f1 = np.array([p.f1 for p in front], dtype=float)
    f2 = np.array([p.f2 for p in front], dtype=float)
    f1n = (f1 - f1.min()) / (f1.max() - f1.min() + 1e-9)
    f2n = (f2 - f2.min()) / (f2.max() - f2.min() + 1e-9)
    d = np.sqrt(f1n**2 + f2n**2)
    return int(np.argmin(d))


# =====================
# Step 6. 敏感性分析
# =====================

def sensitivity_analysis(weeks: list[WeekData], alphas: list[float], runs: int = 500) -> pd.DataFrame:
    # 只扰动 V_hat，保持 S_norm 不变
    rows: list[dict] = []

    for a in alphas:
        psi_vals = []
        cv_vhat_vals = []
        for _ in range(runs):
            ratio_all = []
            # season -> method -> (rho_fan list, rho_judge list)
            stats: dict[int, dict[str, tuple[list[float], list[float]]]] = {}
            for w in weeks:
                eps = np.random.uniform(1 - a, 1 + a, size=len(w.v_hat))
                v_tilde = w.v_hat * eps
                v_new = v_tilde / np.sum(v_tilde)
                mask = w.v_hat > 0
                if np.any(mask):
                    ratio_all.extend((v_new[mask] / w.v_hat[mask]).tolist())
                r_v = _rank_desc(v_new)
                p_v = len(v_new) - r_v + 1
                # Percentage 路径
                t_perc = 0.5 * w.s_norm + 0.5 * v_new
                r_final_perc = _rank_desc(t_perc)
                rho_fan_p = _spearman(r_final_perc, r_v)
                rho_judge_p = _spearman(r_final_perc, w.r_s)

                # Rank 路径
                t_rank = 0.5 * w.p_s + 0.5 * p_v
                r_final_rank = _rank_desc(t_rank)
                rho_fan_r = _spearman(r_final_rank, r_v)
                rho_judge_r = _spearman(r_final_rank, w.r_s)

                season_stats = stats.setdefault(w.season, {
                    "Percentage": ([], []),
                    "Rank": ([], []),
                })

                if np.isfinite(rho_fan_p):
                    season_stats["Percentage"][0].append(float(rho_fan_p))
                if np.isfinite(rho_judge_p):
                    season_stats["Percentage"][1].append(float(rho_judge_p))

                if np.isfinite(rho_fan_r):
                    season_stats["Rank"][0].append(float(rho_fan_r))
                if np.isfinite(rho_judge_r):
                    season_stats["Rank"][1].append(float(rho_judge_r))

            psi_list = []
            for season, method_dict in stats.items():
                for method, (fan_list, judge_list) in method_dict.items():
                    if fan_list and judge_list:
                        corr_fan = float(np.mean(fan_list))
                        corr_judge = float(np.mean(judge_list))
                        psi = corr_fan / corr_judge if corr_judge != 0 else np.nan
                        if np.isfinite(psi):
                            psi_list.append(float(psi))

            psi_vals.append(float(np.mean(psi_list)) if psi_list else float("nan"))

            ratio_all = np.array(ratio_all, dtype=float)
            if ratio_all.size > 0 and np.mean(ratio_all) != 0:
                cv_vhat_vals.append(float(np.std(ratio_all) / np.mean(ratio_all)))

        psi_vals = np.array(psi_vals, dtype=float)
        cv_psi = float(np.std(psi_vals) / np.mean(psi_vals)) if np.mean(psi_vals) != 0 else float("nan")
        cv_vhat = float(np.mean(cv_vhat_vals)) if cv_vhat_vals else float("nan")
        s_index = float(cv_psi / cv_vhat) if (np.isfinite(cv_psi) and np.isfinite(cv_vhat) and cv_vhat != 0) else float("nan")
        rows.append(
            {
                "alpha": a,
                "psi_mean": float(np.mean(psi_vals)),
                "psi_std": float(np.std(psi_vals)),
                "psi_p025": float(np.quantile(psi_vals, 0.025)),
                "psi_p975": float(np.quantile(psi_vals, 0.975)),
                "cv_psi": cv_psi,
                "cv_vhat": cv_vhat,
                "S": s_index,
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20260131)
    args = parser.parse_args()

    np.random.seed(args.seed)
    TASK2_DIR.mkdir(parents=True, exist_ok=True)

    weeks, name_map, issues = load_data()

    # === 子任务 1：机制偏向性对比 ===
    bias_df = compute_bias_audit(weeks, alpha=0.5)
    bias_df.to_csv(TASK2_DIR / "bias_audit_results.csv", index=False)

    # === 子任务 2：争议案例一致性分析 ===
    stress_df = compute_stress_test(weeks, name_map=name_map, alpha=0.5)
    stress_df.to_csv(TASK2_DIR / "counterfactual_displacement.csv", index=False)

    # === 子任务 3：Bottom-2 影响评估 ===
    impact_df = compute_intervention_impact(weeks, alpha=0.5)
    impact_df.to_csv(TASK2_DIR / "intervention_impact_log.csv", index=False)

    # === 子任务 4：NSGA-II ===
    pop = nsga2(weeks, pop_size=30, generations=50)
    # 取最终非支配前沿
    fronts = _non_dominated_sort(pop)
    front = fronts[0] if fronts else pop
    knee_idx = select_knee(front) if front else -1

    rows = []
    for i, ind in enumerate(front, start=1):
        rows.append(
            {
                "Solution_ID": i,
                "Param_Judge_Weight": float(ind.alpha),
                "Param_Method": ind.method,
                "Param_Intervention": bool(ind.intervention),
                "Obj_Integrity_Loss": float(ind.f1),
                "Obj_Engagement_Loss": float(ind.f2),
                "Is_Recommended": bool(i - 1 == knee_idx),
            }
        )

    pd.DataFrame(rows).to_csv(TASK2_DIR / "optimization_pareto_front.csv", index=False)

    # === 敏感性分析 ===
    sens_df = sensitivity_analysis(weeks, alphas=[0.0, 0.02, 0.05, 0.08, 0.10], runs=500)
    sens_df.to_csv(TASK2_DIR / "sensitivity_analysis.csv", index=False)

    # issues
    with (TASK2_DIR / "issues.md").open("w", encoding="utf-8") as f:
        f.write("# task2 数据/逻辑问题记录\n\n")
        for it in issues:
            f.write(f"- {it}\n")

    print("Done. Outputs saved to:", TASK2_DIR)


if __name__ == "__main__":
    main()
