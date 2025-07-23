import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import argparse
from string import ascii_lowercase  # for subplot labels

# PGF + LaTeX configuration
plt.rcParams.update({
    "pgf.texsystem": "pdflatex",
    "text.usetex": True,
    "font.family": "serif",
    "axes.labelsize": 12,
    "font.size": 12,
    "legend.fontsize": 11,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "pgf.rcfonts": False,
})

def plot_absolute_time(ax, df):
    # Vivid and clear colors
    colors = {
        'Exact Gradient': '#00429d',   # Deep royal blue
        'Inexact Gradient': '#007f2f', # Forest green
        'Inexact BFGS': '#b10026'      # Crimson red
    }

    for label, color, col in zip(colors.keys(), colors.values(),
                                 ['TimeExact', 'TimeInexact', 'TimeBFGS']):
        ax.plot(df['M'], df[col], color=color, linestyle='-', linewidth=2.2, label=label)

    ax.set_xlabel(r'Interior Points ($M$)')
    ax.set_ylabel(r'Optimization Time ($s$)')
    ax.grid(axis='y', linestyle=':', linewidth=0.8, alpha=0.7)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(frameon=False)

def plot_percentage_reduction(ax, df, col, label):
    ax.plot(df['M'], df[col],
            linestyle='-', linewidth=1.8,
            marker='o', markersize=5,
            markeredgewidth=0.8, markeredgecolor='black',
            color='blue', label=label)

    avg_value = np.mean(df[col])
    ax.axhline(y=avg_value, color='red', linestyle='--', linewidth=1.5,
               label=fr'Average: {avg_value:.2f}\%')

    ax.set_xlabel(r'Interior Points ($M$)')
    ax.set_ylabel(r'Percentage Reduction (\%)')
    ax.grid(axis='y', linestyle=':', linewidth=0.8, alpha=0.7)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(frameon=False)

def main():
    parser = argparse.ArgumentParser(description="Generate optimization plots.")
    parser.add_argument('--folder', required=True,
                        help="Folder containing optimizer_comparison.csv")
    args = parser.parse_args()

    input_folder = args.folder
    csv_path = os.path.join(input_folder, 'optimizer_comparison.csv')
    output_folder = os.path.join(input_folder, 'plots')
    os.makedirs(output_folder, exist_ok=True)

    df = pd.read_csv(csv_path, sep=',', decimal='.')

    # === Individual Plot: Absolute Time ===
    fig_time, ax_time = plt.subplots(figsize=(6, 4))
    plot_absolute_time(ax_time, df)
    fig_time.tight_layout()
    for ext in ['pgf', 'pdf', 'png']:
        fig_time.savefig(os.path.join(output_folder, f'optimization_time.{ext}'), dpi=300)
    plt.close(fig_time)

    # === Individual Plots: Percentage Reductions ===
    percentage_metrics = [
        ('PercRed_BFGS_Inexact', r'Inexact BFGS vs Inexact Gradient'),
        ('PercRed_Inexact_Exact', r'Inexact Gradient vs Exact Gradient'),
        ('PercRed_BFGS_Exact', r'Inexact BFGS vs Exact Gradient'),
    ]

    for col, label in percentage_metrics:
        fig, ax = plt.subplots(figsize=(6, 4))
        plot_percentage_reduction(ax, df, col, label)
        fig.tight_layout()
        base_name = col.lower()
        for ext in ['pgf', 'pdf', 'png']:
            fig.savefig(os.path.join(output_folder, f'{base_name}.{ext}'), dpi=300)
        plt.close(fig)

      # === Combined Summary Plot ===
    fig, axs = plt.subplots(2, 2, figsize=(10, 8))
    axs = axs.flatten()

    subplot_titles = [
        "Absolute Optimization Time",
        "Inexact BFGS vs Inexact Gradient",
        "Inexact Gradient vs Exact Gradient",
        "Inexact BFGS vs Exact Gradient"
    ]

    # First plot: absolute time
    plot_absolute_time(axs[0], df)

    # Remaining: percentage reductions
    for i, (col, _) in enumerate(percentage_metrics, start=1):
        plot_percentage_reduction(axs[i], df, col, "")

    # Add (a) Text Below Each Plot (Centered)
    for i, ax in enumerate(axs):
        ax.set_title("")  # Ensure no top titles
        ax.annotate(f"({ascii_lowercase[i]}) {subplot_titles[i]}",
                    xy=(0.5, -0.28), xycoords='axes fraction',
                    ha='center', fontsize=12)

    fig.tight_layout(rect=[0, 0.03, 1, 1])  # Leave room for bottom text
    for ext in ['pgf', 'pdf', 'png']:
        fig.savefig(os.path.join(output_folder, f'comparison_summary.{ext}'), dpi=300)
    plt.close(fig)

if __name__ == '__main__':
    main()
