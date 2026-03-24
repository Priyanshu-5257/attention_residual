from pathlib import Path
import argparse
import random

import matplotlib.pyplot as plt
import pandas as pd


DEFAULT_VANILLA_DIR = "outputs_vanilla"
DEFAULT_ATTENRES_DIR = "outputs_attenRes"
DEFAULT_OUT_DIR = "comparison_plots"
HIDDEN_STATE_CSV_NAME = "eval_hidden_state_magnitudes.csv"
RANDOM_SAMPLE_SIZE = 5
RANDOM_SEED = 1337


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare vanilla vs attenRes CSV metrics and generate overlay plots."
    )
    parser.add_argument("--vanilla-dir", default=DEFAULT_VANILLA_DIR)
    parser.add_argument("--attenres-dir", default=DEFAULT_ATTENRES_DIR)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    return parser.parse_args()


def numeric_columns(df, exclude):
    columns = []
    for col in df.columns:
        if col in exclude:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            columns.append(col)
    return columns


def x_axis_for(df):
    if "global_step" in df.columns and "eval_batch_idx" in df.columns:
        max_eval_idx = df["eval_batch_idx"].max()
        divisor = int(max_eval_idx) + 1 if pd.notna(max_eval_idx) else 1
        return df["global_step"] + (df["eval_batch_idx"] / max(divisor, 1)), "global_step+eval_batch_idx"
    if "global_step" in df.columns:
        return df["global_step"], "global_step"
    if "batch_idx" in df.columns:
        return df["batch_idx"], "batch_idx"
    return pd.Series(range(len(df))), "row_index"


def save_overlay_plot(x1, y1, x2, y2, xlabel, ylabel, title, out_file):
    plt.figure(figsize=(10, 5))
    plt.plot(x1, y1, label="vanilla", linewidth=1.5)
    plt.plot(x2, y2, label="attenRes", linewidth=1.5)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file)
    plt.close()


def save_hidden_state_growth_plot(df_vanilla, df_attenres, out_file):
    block_cols = [
        c for c in df_vanilla.columns
        if c in df_attenres.columns and c.startswith("block_") and c.endswith("_magnitude")
    ]
    block_cols = sorted(block_cols, key=lambda c: int(c.split("_")[1]))

    if not block_cols:
        return
    if "batch_idx" not in df_vanilla.columns or "batch_idx" not in df_attenres.columns:
        return

    common_batch_idx = sorted(
        set(df_vanilla["batch_idx"].dropna().astype(int).tolist())
        & set(df_attenres["batch_idx"].dropna().astype(int).tolist())
    )
    if not common_batch_idx:
        return

    sample_size = min(RANDOM_SAMPLE_SIZE, len(common_batch_idx))
    sampled_batch_idx = random.Random(RANDOM_SEED).sample(common_batch_idx, sample_size)

    x = list(range(len(block_cols)))
    x_tick_labels = [str(i) for i in x]

    plt.figure(figsize=(10, 6))
    for batch_idx in sampled_batch_idx:
        row_v = df_vanilla[df_vanilla["batch_idx"] == batch_idx]
        row_a = df_attenres[df_attenres["batch_idx"] == batch_idx]
        if row_v.empty or row_a.empty:
            continue

        y_v = row_v.iloc[0][block_cols].astype(float).tolist()
        y_a = row_a.iloc[0][block_cols].astype(float).tolist()
        plt.plot(x, y_v, marker="o", linewidth=1.5, label=f"vanilla (batch {batch_idx})")
        plt.plot(x, y_a, marker="x", linestyle="--", linewidth=1.5, label=f"attenRes (batch {batch_idx})")

    plt.xlabel("block_number")
    plt.ylabel("hidden_state_magnitude")
    plt.title("Hidden state magnitude growth over blocks (sampled 5 batches)")
    plt.xticks(x, x_tick_labels)
    plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file)
    plt.close()


def compare_dataframes(df_vanilla, df_attenres, csv_name, out_root):
    if csv_name == HIDDEN_STATE_CSV_NAME:
        save_hidden_state_growth_plot(
            df_vanilla,
            df_attenres,
            out_root / Path(csv_name).stem / "growth_over_blocks_sampled5.png",
        )

    if "split" in df_vanilla.columns and "split" in df_attenres.columns:
        splits = sorted(set(df_vanilla["split"].dropna().unique()) & set(df_attenres["split"].dropna().unique()))
        for split_name in splits:
            sub_v = df_vanilla[df_vanilla["split"] == split_name].reset_index(drop=True)
            sub_a = df_attenres[df_attenres["split"] == split_name].reset_index(drop=True)
            compare_single_view(
                sub_v,
                sub_a,
                csv_name,
                out_root / Path(csv_name).stem / f"split_{split_name}",
                split_label=f"split={split_name}",
            )
    else:
        compare_single_view(
            df_vanilla,
            df_attenres,
            csv_name,
            out_root / Path(csv_name).stem,
            split_label=None,
        )


def compare_single_view(df_vanilla, df_attenres, csv_name, out_dir, split_label=None):
    x_v, x_name_v = x_axis_for(df_vanilla)
    x_a, x_name_a = x_axis_for(df_attenres)
    x_label = x_name_v if x_name_v == x_name_a else f"{x_name_v} / {x_name_a}"

    common_cols = [c for c in df_vanilla.columns if c in df_attenres.columns]
    excluded = {"split", "global_step", "eval_batch_idx", "batch_idx"}
    numeric_common = [
        c
        for c in common_cols
        if c not in excluded
        and pd.api.types.is_numeric_dtype(df_vanilla[c])
        and pd.api.types.is_numeric_dtype(df_attenres[c])
    ]

    for col in numeric_common:
        y_v = df_vanilla[col]
        y_a = df_attenres[col]
        if y_v.isna().all() and y_a.isna().all():
            continue

        title = f"{csv_name} - {col}"
        if split_label:
            title = f"{title} ({split_label})"

        save_overlay_plot(
            x_v,
            y_v,
            x_a,
            y_a,
            x_label,
            col,
            title,
            out_dir / f"{col}.png",
        )


def main():
    args = parse_args()

    vanilla_dir = Path(args.vanilla_dir)
    attenres_dir = Path(args.attenres_dir)
    out_dir = Path(args.out_dir)

    if not vanilla_dir.exists():
        raise FileNotFoundError(f"Vanilla directory not found: {vanilla_dir}")
    if not attenres_dir.exists():
        raise FileNotFoundError(f"attenRes directory not found: {attenres_dir}")

    vanilla_csvs = {p.name: p for p in vanilla_dir.glob("*.csv")}
    attenres_csvs = {p.name: p for p in attenres_dir.glob("*.csv")}
    common_csv_names = sorted(set(vanilla_csvs) & set(attenres_csvs))

    if not common_csv_names:
        raise RuntimeError("No common CSV files found between output folders.")

    for csv_name in common_csv_names:
        df_vanilla = pd.read_csv(vanilla_csvs[csv_name])
        df_attenres = pd.read_csv(attenres_csvs[csv_name])
        compare_dataframes(df_vanilla, df_attenres, csv_name, out_dir)

    print(f"Generated comparison plots in: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
