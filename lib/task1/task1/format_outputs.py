from __future__ import annotations

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent


def main() -> None:
    # 1) Model_Ready_Data: keep a strict-minimal version, and preserve the richer one.
    full_path = HERE / "Model_Ready_Data.csv"
    if not full_path.exists():
        raise SystemExit(f"Missing: {full_path}")

    full = pd.read_csv(full_path)
    # Preserve full
    full_out = HERE / "Model_Ready_Data_full.csv"
    full.to_csv(full_out, index=False)

    minimal_cols = {
        "season": "Season",
        "week": "Week",
        "contestant": "Contestant",
        "score_share": "Score_Share",
        "is_eliminated": "Is_Eliminated",
        "is_active": "Is_Active",
    }
    for c in minimal_cols.keys():
        if c not in full.columns:
            raise SystemExit(f"Model_Ready_Data missing column: {c}")

    minimal = full[list(minimal_cols.keys())].rename(columns=minimal_cols)
    minimal.to_csv(HERE / "Model_Ready_Data.csv", index=False)

    # 2) Fan_Votes_Stats: combine both schemes into one file with a Scheme column.
    vote_files = {
        "percent": HERE / "Fan_Votes_Stats_percent.csv",
        "rank": HERE / "Fan_Votes_Stats_rank.csv",
    }
    combined_votes = []
    for scheme, path in vote_files.items():
        if not path.exists():
            raise SystemExit(f"Missing: {path}")
        df = pd.read_csv(path)
        # expected internal columns
        need = {"season", "week", "scheme", "contestant", "estimated_v", "v_lower", "v_upper"}
        if not need.issubset(df.columns):
            raise SystemExit(f"{path.name} missing columns: {sorted(need - set(df.columns))}")
        out = df[["season", "week", "contestant", "estimated_v", "v_lower", "v_upper"]].copy()
        out.insert(2, "Scheme", scheme)
        out = out.rename(
            columns={
                "season": "Season",
                "week": "Week",
                "contestant": "Contestant",
                "estimated_v": "Estimated_V",
                "v_lower": "V_Lower",
                "v_upper": "V_Upper",
            }
        )
        combined_votes.append(out)

    pd.concat(combined_votes, ignore_index=True).to_csv(HERE / "Fan_Votes_Stats.csv", index=False)

    # 3) Model_Certainty_Consistency: combine both schemes into one file with Scheme column.
    cc_files = {
        "percent": HERE / "Model_Certainty_Consistency_percent.csv",
        "rank": HERE / "Model_Certainty_Consistency_rank.csv",
    }
    combined_cc = []
    for scheme, path in cc_files.items():
        if not path.exists():
            raise SystemExit(f"Missing: {path}")
        df = pd.read_csv(path)
        need = {"season", "week", "scheme", "avg_certainty", "consistency_score", "is_consistent"}
        if not need.issubset(df.columns):
            raise SystemExit(f"{path.name} missing columns: {sorted(need - set(df.columns))}")
        out = df[["season", "week", "avg_certainty", "consistency_score", "is_consistent"]].copy()
        out.insert(2, "Scheme", scheme)
        out = out.rename(
            columns={
                "season": "Season",
                "week": "Week",
                "avg_certainty": "Avg_Certainty",
                "consistency_score": "Consistency_Score",
                "is_consistent": "Is_Consistent",
            }
        )
        combined_cc.append(out)

    pd.concat(combined_cc, ignore_index=True).to_csv(
        HERE / "Model_Certainty_Consistency.csv", index=False
    )

    print("Wrote:")
    print("- Model_Ready_Data.csv (minimal)")
    print("- Model_Ready_Data_full.csv")
    print("- Fan_Votes_Stats.csv")
    print("- Model_Certainty_Consistency.csv")


if __name__ == "__main__":
    main()
