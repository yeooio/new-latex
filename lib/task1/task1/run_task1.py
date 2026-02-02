from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "ms_data(1)" / "ms_data"
WEEK_PANEL2_PATH = DATA_DIR / "week_panel2.csv"

OUT_DIR = Path(__file__).resolve().parent


Scheme = Literal["percent", "rank"]
ElimMode = Literal["Single", "Multi", "Rank", "Bottom-2"]


@dataclass(frozen=True)
class WeekCase:
    """一个 (season, week) 的建模切片。

    只保留 GLBI 反演需要的最小信息：当周在赛集合、评委侧信息、以及“本周出局者集合”。
    """

    season: int
    week: int
    scheme: Scheme
    elim_mode: ElimMode
    active_contestants: list[str]
    judge_sum: np.ndarray  # shape (n,)
    judge_percent: np.ndarray  # shape (n,), NaN if not defined
    judge_rank: np.ndarray  # shape (n,), int-like, NaN if not defined
    eliminated_idx: list[int]  # indices into active_contestants


def _dense_rank_desc(values: np.ndarray) -> np.ndarray:
    """对一维数组做从大到小的 dense rank。

    dense 的含义：并列同名次，后续名次不跳号。
    """
    order = np.argsort(-values, kind="mergesort")
    ranks = np.empty_like(order, dtype=int)
    r = 1
    ranks[order[0]] = r
    for i in range(1, len(values)):
        if values[order[i]] != values[order[i - 1]]:
            r += 1
        ranks[order[i]] = r
    return ranks


def load_week_panel2() -> pd.DataFrame:
    """读取两次预处理后的长表 week_panel2。

    该表中：
    - judge_sum: 当周评委打分求和
    - judge_percent: active=1 的当周得分占比（用于百分比制）
    - judge_rank: active=1 的当周评委名次（用于排名制）
    - exit_week/exit_type: 由预处理从 results/0 分推断出的退出信息
    """
    if not WEEK_PANEL2_PATH.exists():
        raise FileNotFoundError(f"Missing: {WEEK_PANEL2_PATH}")
    wp2 = pd.read_csv(WEEK_PANEL2_PATH)
    required = {"contestant_id", "season", "week", "judge_sum", "active", "exit_week", "exit_type", "judge_percent", "judge_rank"}
    if not required.issubset(set(wp2.columns)):
        raise ValueError(f"week_panel2.csv missing columns: {sorted(required - set(wp2.columns))}")
    return wp2


def _season_scheme(season: int) -> Scheme:
    # As described in the C problem statement appendix:
    # - seasons 1-2: rank
    # - seasons 3-27: percent
    # - seasons 28-34: rank
    return "percent" if (3 <= season <= 27) else "rank"


def find_week_cases(wp2: pd.DataFrame) -> tuple[list[WeekCase], list[str]]:
    """从全量 week_panel2 中提取“可建模周次”。

    关键点：
    - 本实现以预处理出的 (exit_week == week) 作为“本周出局者集合 E_w”。
    - elim_cnt==0 的周次（决赛/零淘汰周）需要赛季最终名次 P_{i,s} 才能做顺序统计量约束，
      但当前预处理数据未提供该字段，因此只能跳过。
    """
    issues: list[str] = []

    df = wp2.copy()
    df["exit_type"] = df["exit_type"].astype(str).str.lower()
    df["week"] = pd.to_numeric(df["week"], errors="coerce")
    df["exit_week"] = pd.to_numeric(df["exit_week"], errors="coerce")

    # 数据审计：judge_percent 在每个 (season, week) 内对 active=1 的和应该为 1
    active = df[df["active"] == 1]
    sums = active.groupby(["season", "week"], sort=False)["judge_percent"].sum(min_count=1)
    bad_sum = sums[(sums.notna()) & (np.abs(sums - 1.0) > 1e-6)]
    if not bad_sum.empty:
        issues.append(
            "judge_percent 在部分(season,week)内对 active=1 求和不为 1（可能有缺失/分母为0/数据异常）。"
        )

    cases: list[WeekCase] = []

    for (season, week), group in df.groupby(["season", "week"], sort=True):
        group = group.copy()
        active_group = group[group["active"] == 1].copy()
        if active_group.empty:
            continue

        # 淘汰者集合 E_w：本周出局（eliminated + withdrew）
        # 注意：这里的“本周出局”完全依赖预处理的 exit_week/exit_type。
        elim_set = active_group[(active_group["exit_week"].notna()) & (active_group["exit_week"] == float(week))]
        elim_set = elim_set[elim_set["exit_type"].isin(["eliminated", "withdrew"])]

        if elim_set.empty:
            # elim_cnt == 0（决赛/零淘汰周）需要 P_{i,s} 才能做顺序统计量约束；当前预处理数据缺失该字段。
            continue

        active_contestants = active_group["contestant_id"].astype(str).tolist()
        judge_sum = active_group["judge_sum"].to_numpy(dtype=float)

        judge_percent = active_group["judge_percent"].to_numpy(dtype=float)
        judge_rank = active_group["judge_rank"].to_numpy(dtype=float)

        season_i = int(season)
        week_i = int(week)
        scheme: Scheme = _season_scheme(season_i)

        # If judge_percent is missing for some active contestants, flag and skip
        if scheme == "percent" and np.isnan(judge_percent).any():
            issues.append(f"season={season_i} week={week_i}: active=1 但 judge_percent 存在 NaN，无法用百分比合成规则。")
            continue

        # If judge_rank is missing, recompute from judge_sum as dense rank
        if scheme == "rank" and np.isnan(judge_rank).any():
            issues.append(f"season={season_i} week={week_i}: judge_rank 存在 NaN，已用 judge_sum 重新计算 dense rank。")
            judge_rank = _dense_rank_desc(judge_sum).astype(float)

        elim_ids = set(elim_set["contestant_id"].astype(str).tolist())
        eliminated_idx = [i for i, cid in enumerate(active_contestants) if cid in elim_ids]

        if len(eliminated_idx) == 0:
            issues.append(f"season={season} week={week}: 无法在 active 集合中定位淘汰者（数据不一致）。")
            continue

        m = len(eliminated_idx)
        if m == 0:
            continue

        # 若本周“出局者集合”覆盖了所有 active（无幸存者），通常对应赛季结束/决赛周。
        # 这种情况需要 P_{i,s} 才能施加顺序统计量约束；当前数据缺失，因此跳过。
        if m >= len(active_contestants):
            issues.append(
                f"season={season_i} week={week_i}: E_w 覆盖全部 active（无幸存者），疑似决赛/赛季结束周；缺少 P_{{i,s}}，已跳过。"
            )
            continue

        # 依据 task1.md 定义 Elim_Mode
        # - Multi: 多人淘汰（elim_cnt > 1）
        # - Bottom-2: 从第 28 季起加入“bottom two + judges choose”机制，这里使用 bottom-2 约束
        # - Rank/Single: 常规单人淘汰
        if m > 1:
            elim_mode: ElimMode = "Multi"
        else:
            if season_i >= 28:
                elim_mode = "Bottom-2"
            else:
                elim_mode = "Rank" if scheme == "rank" else "Single"

        cases.append(
            WeekCase(
                season=season_i,
                week=week_i,
                scheme=scheme,
                elim_mode=elim_mode,
                active_contestants=active_contestants,
                judge_sum=judge_sum,
                judge_percent=judge_percent,
                judge_rank=judge_rank,
                eliminated_idx=eliminated_idx,
            )
        )

    multi = [c for c in cases if len(c.eliminated_idx) > 1]
    if multi:
        issues.append(f"存在多淘汰周（double elimination 等）：共 {len(multi)} 个(season,week)；已按文档 Multi 约束处理（淘汰集合严格位于全场底部）。")

    # Note: elim_cnt==0 (finals / no-elimination weeks) need final rank P_{i,s} which is absent here.
    issues.append("提示：预处理数据未包含赛季最终名次 P_{i,s}，因此无法对 elim_cnt=0（决赛/零淘汰周）施加顺序统计量约束；这些周次已被跳过。")

    return cases, issues


def sample_simplex(n_samples: int, n_dim: int, rng: np.random.Generator) -> np.ndarray:
    """在 N 维单位单纯形上均匀采样。

    这里用 Dirichlet(alpha=1) 等价实现文档中的“在单纯形上均匀采样”。
    """
    # Uniform on simplex via Dirichlet(alpha=1)
    return rng.dirichlet(np.ones(n_dim, dtype=float), size=n_samples).astype(np.float32)


def fan_rank_dense_desc(v: np.ndarray) -> np.ndarray:
    """对每个样本的粉丝票 v 做从大到小的 dense rank。

    输入 v: shape (n_samples, n_contestants)
    输出: rank 同 shape，1 表示最高票。
    """
    # v shape (n_samples, n)
    order = np.argsort(-v, axis=1, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.int16)
    # fill ranks using positions
    row_idx = np.arange(v.shape[0])[:, None]
    ranks[row_idx, order] = np.arange(1, v.shape[1] + 1, dtype=np.int16)[None, :]
    return ranks.astype(np.int16)


def glbi_week(
    case: WeekCase,
    n_samples: int,
    rng: np.random.Generator,
    *,
    bottom_k: int = 2,
) -> tuple[np.ndarray, int]:
    """Generalized LBI filtering per task1.md.

        说明（与 task1.md 对齐的严格约束）：
        - 百分比制（S3-27）：T = S + V，低者淘汰
            - Single: 淘汰者 k 满足 T_k < min(T_others)
            - Multi: max(T_elim) < min(T_survivors)
        - 排名积分制（S1-2, S28-34）：RankSum = Rank(S) + Rank(V)，高者更差
            - Rank: 淘汰者 k 满足 RankSum_k > max(RankSum_others)
            - Multi: min(RankSum_elim) > max(RankSum_survivors)
            - Bottom-2: 淘汰者 k 需位于 RankSum 的 bottom-k（默认 k=2）
    """

    n = len(case.active_contestants)
    v = sample_simplex(n_samples=n_samples, n_dim=n, rng=rng)  # (S,n)
    elim_set = set(case.eliminated_idx)
    m = len(case.eliminated_idx)

    if m <= 0:
        return v[:0], 0

    # 1) 百分比制：T = S + V（低者淘汰）
    if case.scheme == "percent":
        total = v + case.judge_percent.astype(np.float32)[None, :]
        if case.elim_mode == "Single":
            k = next(iter(elim_set))
            others = [i for i in range(n) if i != k]
            ok = total[:, int(k)] < np.min(total[:, others], axis=1)
        else:
            elim_idx = np.asarray(sorted(elim_set), dtype=int)
            surv_idx = np.asarray([i for i in range(n) if i not in elim_set], dtype=int)
            if surv_idx.size == 0:
                return v[:0], 0
            ok = np.max(total[:, elim_idx], axis=1) < np.min(total[:, surv_idx], axis=1)
    else:
        # 2) 排名制：RankSum = Rank(judge) + Rank(fan)（高者更差）
        jr = case.judge_rank.astype(np.float32)[None, :]
        fr = fan_rank_dense_desc(v).astype(np.float32)
        ranksum = jr + fr

        if case.elim_mode == "Bottom-2" and m == 1:
            k = next(iter(elim_set))
            bk = int(bottom_k)
            if bk < 2:
                bk = 2
            if bk > n:
                bk = n
            worstk = np.argpartition(ranksum, kth=n - bk, axis=1)[:, n - bk :]
            ok = np.any(worstk == int(k), axis=1)
        elif case.elim_mode == "Multi":
            elim_idx = np.asarray(sorted(elim_set), dtype=int)
            surv_idx = np.asarray([i for i in range(n) if i not in elim_set], dtype=int)
            if surv_idx.size == 0:
                return v[:0], 0
            ok = np.min(ranksum[:, elim_idx], axis=1) > np.max(ranksum[:, surv_idx], axis=1)
        else:
            k = next(iter(elim_set))
            others = [i for i in range(n) if i != k]
            ok = ranksum[:, int(k)] > np.max(ranksum[:, others], axis=1)

    valid = v[ok]
    return valid, int(ok.sum())


def summarize_valid_votes(valid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """对有效解集 Ω_w 统计：均值、95%区间、IQR。

    - Estimated_V: 几何质心（这里用样本均值近似）
    - V_Lower/V_Upper: 2.5% / 97.5%
    - IQR: Q3 - Q1（用于确定性 C = 1/IQR）
    """
    # returns mean, q025, q975, iqr
    mean = valid.mean(axis=0)
    q025 = np.quantile(valid, 0.025, axis=0)
    q975 = np.quantile(valid, 0.975, axis=0)
    q25 = np.quantile(valid, 0.25, axis=0)
    q75 = np.quantile(valid, 0.75, axis=0)
    iqr = q75 - q25
    return mean, q025, q975, iqr


def run_glbi(
    cases: list[WeekCase],
    n_samples: int,
    seed: int,
    *,
    bottom_k: int = 2,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """逐周运行 GLBI，并输出两张表：

    - Fan_Votes_Stats.csv: 每个 (season,week,contestant) 的粉丝票估计与区间
    - Model_Certainty_Consistency.csv: 每个 (season,week) 的一致性/确定性汇总
    """
    rng = np.random.default_rng(seed)

    rows_votes: list[dict] = []
    rows_week: list[dict] = []
    issues: list[str] = []

    for idx, case in enumerate(cases, start=1):
        valid, n_valid = glbi_week(case=case, n_samples=n_samples, rng=rng, bottom_k=bottom_k)
        consistency = n_valid / float(n_samples)

        if n_valid == 0:
            issues.append(
                f"season={case.season} week={case.week} mode={case.elim_mode}: N_valid=0（该周结果与该模式约束不相容，或规则与预处理标签不一致）。"
            )
            rows_week.append({
                "Season": case.season,
                "Week": case.week,
                "Avg_Certainty": np.nan,
                "Consistency_Score": 0.0,
                "Is_Consistent": False,
                "Elim_Mode": case.elim_mode,
                "Min_Certainty": np.nan,
                "Max_Certainty": np.nan,
            })
            continue

        mean, q025, q975, iqr = summarize_valid_votes(valid)
        # C_{i,w} = 1 / IQR(V_{i,w})
        certainty = np.where(iqr > 0, 1.0 / iqr, np.inf)
        finite = np.isfinite(certainty)
        avg_certainty = float(np.mean(certainty[finite])) if np.any(finite) else np.nan
        min_certainty = float(np.min(certainty[finite])) if np.any(finite) else np.nan
        max_certainty = float(np.max(certainty[finite])) if np.any(finite) else np.nan

        rows_week.append({
            "Season": case.season,
            "Week": case.week,
            "Avg_Certainty": avg_certainty,
            "Consistency_Score": consistency,
            "Is_Consistent": bool(n_valid > 0),
            "Elim_Mode": case.elim_mode,
            "Min_Certainty": min_certainty,
            "Max_Certainty": max_certainty,
        })

        for c, mu, lo, hi in zip(case.active_contestants, mean, q025, q975):
            rows_votes.append({
                "Season": case.season,
                "Week": case.week,
                "Contestant": c,
                "Estimated_V": float(mu),
                "V_Lower": float(lo),
                "V_Upper": float(hi),
                "Elim_Mode": case.elim_mode,
            })

        if idx % 25 == 0:
            print(f"processed {idx}/{len(cases)} weeks ...")

    df_votes = pd.DataFrame(rows_votes)
    df_week = pd.DataFrame(rows_week)
    return df_votes, df_week, issues


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=20260130)
    parser.add_argument(
        "--bottom-k",
        type=int,
        default=2,
        help="仅对 Elim_Mode=Bottom-2 生效：将‘Bottom-2’泛化为‘Bottom-k’（默认 2）。",
    )
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    wp2 = load_week_panel2()

    cases, issues = find_week_cases(wp2)
    print(f"Running GLBI with {len(cases)} labeled weeks, samples={args.samples} ...")

    votes, week_stats, issues_run = run_glbi(
        cases=cases,
        n_samples=args.samples,
        seed=args.seed,
        bottom_k=args.bottom_k,
    )

    votes_path = OUT_DIR / "Fan_Votes_Stats.csv"
    week_path = OUT_DIR / "Model_Certainty_Consistency.csv"
    votes.to_csv(votes_path, index=False)
    week_stats.to_csv(week_path, index=False)

    issues_all = issues + issues_run
    issues_path = OUT_DIR / "issues.md"
    with issues_path.open("w", encoding="utf-8") as f:
        f.write("# 预处理数据与模型逻辑检查\n\n")
        if issues_all:
            for m in issues_all:
                f.write(f"- {m}\n")
        else:
            f.write("- 未发现明显问题。\n")

    print("Done. Outputs saved to:", OUT_DIR)


if __name__ == "__main__":
    main()
