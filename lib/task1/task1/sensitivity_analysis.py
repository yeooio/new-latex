from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import run_task1


OUT_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Experiment:
    name: str
    samples: int
    seed: int
    bottom_k: int


def _load_baseline() -> tuple[pd.DataFrame, pd.DataFrame]:
    votes_path = OUT_DIR / "Fan_Votes_Stats.csv"
    week_path = OUT_DIR / "Model_Certainty_Consistency.csv"
    if not votes_path.exists() or not week_path.exists():
        raise FileNotFoundError(
            "Baseline CSV not found. Please run: python task1/run_task1.py --samples 100000"
        )
    votes = pd.read_csv(votes_path)
    week = pd.read_csv(week_path)
    return votes, week


def _week_summary(df_week: pd.DataFrame) -> dict:
    return {
        "n_weeks": int(len(df_week)),
        "mean_consistency": float(df_week["Consistency_Score"].mean()),
        "median_consistency": float(df_week["Consistency_Score"].median()),
        "min_consistency": float(df_week["Consistency_Score"].min()),
        "p10_consistency": float(df_week["Consistency_Score"].quantile(0.10)),
        "p90_consistency": float(df_week["Consistency_Score"].quantile(0.90)),
        "frac_inconsistent": float((~df_week["Is_Consistent"].astype(bool)).mean()),
    }


def _compare_votes(baseline_votes: pd.DataFrame, variant_votes: pd.DataFrame) -> dict:
    key = ["Season", "Week", "Contestant"]

    b = baseline_votes[key + ["Estimated_V"]].rename(columns={"Estimated_V": "Estimated_V_base"})
    v = variant_votes[key + ["Estimated_V"]].rename(columns={"Estimated_V": "Estimated_V_var"})

    m = b.merge(v, on=key, how="inner")
    if m.empty:
        return {"n_rows": 0, "mad": np.nan, "max_abs": np.nan, "p95_abs": np.nan}

    diff = (m["Estimated_V_var"] - m["Estimated_V_base"]).to_numpy(dtype=float)
    abs_diff = np.abs(diff)

    return {
        "n_rows": int(len(m)),
        "mad": float(abs_diff.mean()),
        "max_abs": float(abs_diff.max()),
        "p95_abs": float(np.quantile(abs_diff, 0.95)),
    }


def _to_md_table(rows: list[dict], columns: list[str]) -> str:
    lines = []
    lines.append("| " + " | ".join(columns) + " |")
    lines.append("| " + " | ".join(["---"] * len(columns)) + " |")
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(c, "")) for c in columns) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="更快的灵敏度分析（更少实验）。")
    args = parser.parse_args()

    baseline_votes, baseline_week = _load_baseline()

    wp2 = run_task1.load_week_panel2()
    cases, issues_find = run_task1.find_week_cases(wp2)

    experiments = [
        Experiment("E1_samples20k", samples=20_000, seed=20260130, bottom_k=2),
        Experiment("E2_seed", samples=20_000, seed=20260131, bottom_k=2),
        Experiment("E3_samples50k", samples=50_000, seed=20260130, bottom_k=2),
        Experiment("E4_bottom3", samples=20_000, seed=20260130, bottom_k=3),
    ]
    if args.fast:
        experiments = [
            Experiment("E1_samples20k", samples=20_000, seed=20260130, bottom_k=2),
            Experiment("E2_bottom3", samples=20_000, seed=20260130, bottom_k=3),
        ]

    base_week_sum = _week_summary(baseline_week)

    results_week = []
    results_votes = []
    issues_all = list(issues_find)

    for exp in experiments:
        print(f"Running {exp.name}: samples={exp.samples} seed={exp.seed} bottom_k={exp.bottom_k}")
        votes, week, issues_run = run_task1.run_glbi(
            cases=cases,
            n_samples=exp.samples,
            seed=exp.seed,
            bottom_k=exp.bottom_k,
        )
        issues_all.extend(issues_run)

        ws = _week_summary(week)
        results_week.append(
            {
                "Experiment": exp.name,
                "samples": exp.samples,
                "seed": exp.seed,
                "bottom_k": exp.bottom_k,
                "mean_K": round(ws["mean_consistency"], 6),
                "median_K": round(ws["median_consistency"], 6),
                "min_K": round(ws["min_consistency"], 6),
                "p10_K": round(ws["p10_consistency"], 6),
                "p90_K": round(ws["p90_consistency"], 6),
                "frac_inconsistent": round(ws["frac_inconsistent"], 6),
            }
        )

        vc = _compare_votes(baseline_votes, votes)
        results_votes.append(
            {
                "Experiment": exp.name,
                "n_rows_compared": vc["n_rows"],
                "MAD(|ΔV|)": f"{vc['mad']:.6f}" if np.isfinite(vc["mad"]) else "nan",
                "P95(|ΔV|)": f"{vc['p95_abs']:.6f}" if np.isfinite(vc["p95_abs"]) else "nan",
                "MAX(|ΔV|)": f"{vc['max_abs']:.6f}" if np.isfinite(vc["max_abs"]) else "nan",
            }
        )

    report_path = OUT_DIR / "Sensitivity_Report.md"

    md = []
    md.append("# 灵敏度分析（Sensitivity Analysis）\n")
    md.append("本报告在不改变最终两份 CSV 的前提下，对 GLBI 的关键超参数/规则做扰动，观察：")
    md.append("- 周级一致性指标 $K_w$（Consistency_Score）的变化")
    md.append("- 粉丝票点估计 $\\hat{V}$ 的稳定性（与基线结果的差异）\n")

    md.append("## 基线（Baseline）\n")
    md.append("基线取 task1 文件夹中已有结果（即 `run_task1.py` 默认输出）：")
    md.append("- `Fan_Votes_Stats.csv`（粉丝票估计）")
    md.append("- `Model_Certainty_Consistency.csv`（一致性/确定性汇总）\n")
    md.append(
        f"基线周数：{base_week_sum['n_weeks']}；mean(K)={base_week_sum['mean_consistency']:.6f}；median(K)={base_week_sum['median_consistency']:.6f}；min(K)={base_week_sum['min_consistency']:.6f}；不一致周比例={base_week_sum['frac_inconsistent']:.6f}\n"
    )

    md.append("## 实验设置\n")
    md.append("扰动维度：")
    md.append("- 采样规模 `samples`：检验蒙特卡洛误差对结果的影响")
    md.append("- 随机种子 `seed`：检验随机性导致的波动")
    md.append("- Bottom-k 规则 `bottom_k`：将 S28+ 的 Bottom-2 近似规则泛化为 Bottom-k，检验规则漂移近似的敏感性\n")

    md.append("## 结果一：周级一致性 K 的敏感性\n")
    md.append(
        _to_md_table(
            results_week,
            [
                "Experiment",
                "samples",
                "seed",
                "bottom_k",
                "mean_K",
                "median_K",
                "min_K",
                "p10_K",
                "p90_K",
                "frac_inconsistent",
            ],
        )
        + "\n"
    )

    md.append("## 结果二：粉丝票点估计的敏感性（对比基线）\n")
    md.append("这里用 `Estimated_V` 的绝对差 $|\\Delta V|$ 做总体汇总（按 Season/Week/Contestant 对齐）。\n")
    md.append(
        _to_md_table(
            results_votes,
            ["Experiment", "n_rows_compared", "MAD(|ΔV|)", "P95(|ΔV|)", "MAX(|ΔV|)"],
        )
        + "\n"
    )

    md.append("## 备注与已知限制\n")
    md.append("- 当前预处理数据未包含赛季最终名次 $P_{i,s}$，因此 `elim_cnt=0` 的决赛/零淘汰周仍会被跳过。")
    md.append("- Bottom-2/Bottom-k 仅是对 S28+ judges save 机制的近似：真实机制还取决于谁进入 bottom-two、评委如何二选一等信息。")

    if issues_all:
        md.append("\n## 运行过程中记录到的提示（Issues）\n")
        # 去重并限制长度，避免报告过长
        uniq = []
        seen = set()
        for it in issues_all:
            if it not in seen:
                seen.add(it)
                uniq.append(it)
        for it in uniq[:50]:
            md.append(f"- {it}")
        if len(uniq) > 50:
            md.append(f"- …（其余 {len(uniq) - 50} 条略）")

    report_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("Saved:", report_path)


if __name__ == "__main__":
    main()
