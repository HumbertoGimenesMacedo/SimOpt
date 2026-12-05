import os
import sys
import configparser
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Add this line before importing pyplot
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter

plt.rcParams.update({
    "text.usetex": True,
    "pgf.texsystem": "pdflatex",
    "font.family": "serif",
    "font.size": 11,
    "text.latex.preamble": r"""
        \usepackage{amsmath}
        \usepackage{bm}
    """,
})

CUSTOM_BLUE = '#1f4e79'

def parse_plot_info(filepath):
    config = configparser.ConfigParser()
    config.read(filepath)
    return config

def get_latex_label(field):
    field = field.lower()
    if field == "fitness":
        return r"$\widetilde{F}(\mathbf{z}_k)$"
    elif field == "gradnorm":
        return r"$\left\|\overline{\nabla} \widetilde{F}(\mathbf{z}_k)\right\|_2$"
    elif field == "time":
        return r"Iteration Time (s)"
    elif field == "solvercalls":
        return r"Solver Calls"
    elif field == "adjointcalls":
        return r"Adjoint Calls"
    else:
        return field

def read_history_csv(path):
    from io import StringIO
    with open(path, 'r') as f:
        lines = f.readlines()

    # Keep only non-comment, non-empty lines
    data_lines = [line.strip() for line in lines if not line.startswith("#") and line.strip()]

    # Detect column count from the header
    if not data_lines:
        raise ValueError("No valid data lines found in CSV.")
    header = data_lines[0]
    expected_cols = len(header.split(","))

    # Filter out malformed rows
    clean_lines = [line for line in data_lines if len(line.split(",")) == expected_cols]

    df = pd.read_csv(StringIO("\n".join(clean_lines)))

    # Drop design vector columns like z_0, z_1, ...
    z_cols = [col for col in df.columns if col.startswith("z_") and col[2:].isdigit()]
    return df.drop(columns=z_cols)

def configure_axes(ax, df, x, y, is_call_plot, force_y_logscale):
    ax.tick_params(axis='both', direction='in', length=6, width=1, top=False, right=False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.2)
    ax.spines['bottom'].set_linewidth(1.2)

    ax.xaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.ticklabel_format(axis='x', style='sci', scilimits=(0, 0))

    if force_y_logscale:
        if (df[y] > 0).all() and df[y].nunique() > 1:
            ax.set_yscale('log')

    if y.lower() == 'time':
        ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
        ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))

    if is_call_plot:
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        if df[y].nunique() == 1:
            val = df[y].iloc[0]
            ax.set_yticks([val - 1, val, val + 1])
        else:
            ymin, ymax = ax.get_ylim()
            delta_y = ymax - ymin
            ax.set_ylim(ymin - 0.05 * delta_y, ymax + 0.05 * delta_y)
        ax.grid(axis='y', which='both', linestyle='--', linewidth=0.5)
    else:
        ax.grid(True, which='both', linestyle='--', linewidth=0.5)

def plot_metric(ax, df, x, y, plot_type, for_pgf=False):
    if for_pgf and plot_type == 'dot':
        ax.plot(df[x], df[y], linewidth=1.2, color=CUSTOM_BLUE)
    elif plot_type == 'line':
        ax.plot(df[x], df[y], linewidth=1.5, color=CUSTOM_BLUE)
    elif plot_type == 'dot':
        ax.plot(df[x], df[y], 'o', markersize=3, color=CUSTOM_BLUE)

def generate_individual_plots(config, base_folder):
    if not config.getboolean("Info", "history", fallback=True):
        print("ℹ️  Skipping individual plots: history not enabled.")
        return

    for section in config.sections():
        if section == "Info":
            continue

        source = config[section].get("source", "status.csv")
        source_path = os.path.join(base_folder, source)
        df = read_history_csv(source_path)
        x = config[section].get("x")
        y = config[section].get("y")
        xlabel = r"$k$" if x.lower() == "iter" else config[section].get("xlabel", x)
        ylabel = get_latex_label(y)
        plot_type = config[section].get("type", "line")
        is_call_plot = y.lower() in ['solvercalls', 'adjointcalls']
        force_y_logscale = y.lower() in ['fitness', 'gradnorm']

        for ext in ['png']:#['pdf', 'png', 'pgf']:
            is_pgf = (ext == 'pgf')
            plt.figure(figsize=(4.5, 3.0))
            plot_metric(plt.gca(), df, x, y, plot_type, for_pgf=is_pgf)
            plt.xlabel(xlabel)
            plt.ylabel(ylabel)
            configure_axes(plt.gca(), df, x, y, is_call_plot, force_y_logscale)

            base_name = os.path.splitext(config[section].get("save_as", f"{y}"))[0]
            out_path = os.path.join(base_folder, f"{base_name}.{ext}")
            plt.savefig(out_path, bbox_inches='tight', dpi=300 if ext == 'png' else None)
            plt.close()
            print(f"📄 Plot for '{section}' saved as {ext.upper()} to: {out_path}")

def generate_combined_plots(config, base_folder):
    if not config.getboolean("Info", "history", fallback=True):
        print("ℹ️  Skipping combined plots: history not enabled.")
        return

    order = [
        ("Fitness", "line", False),
        ("GradNorm", "line", False),
        ("SolverCalls", "dot", True),
        ("AdjointCalls", "dot", True)
    ]

    for ext in ['png']:#['pdf', 'png', 'pgf']:
        is_pgf = (ext == 'pgf')
        fig, axs = plt.subplots(2, 2, figsize=(9, 6))
        axs = axs.flatten()

        for idx, (section, plot_type, is_call_plot) in enumerate(order):
            if section not in config:
                continue
            source = config[section].get("source", "status.csv")
            source_path = os.path.join(base_folder, source)
            df = read_history_csv(source_path)
            x = config[section].get("x")
            y = config[section].get("y")
            xlabel = r"$k$" if x.lower() == "iter" else config[section].get("xlabel", x)
            ylabel = get_latex_label(y)

            ax = axs[idx]
            plot_metric(ax, df, x, y, plot_type, for_pgf=is_pgf)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)

            force_y_logscale = y.lower() in ['fitness', 'gradnorm']
            configure_axes(ax, df, x, y, is_call_plot, force_y_logscale)

        plt.tight_layout()
        out_path = os.path.join(base_folder, f"summary_plots.{ext}")
        plt.savefig(out_path, bbox_inches="tight", dpi=300 if ext == 'png' else None)
        plt.close()
        print(f"📄 Combined summary plot saved as {ext.upper()} to: {out_path}")

def main():
    if len(sys.argv) != 2:
        print("Usage: python plot_from_info.py path/to/plot_info.txt")
        sys.exit(1)

    info_path = sys.argv[1]
    if not os.path.exists(info_path):
        print(f"⚠️ plot_info.txt not found: {info_path}")
        sys.exit(0)

    base_folder = os.path.dirname(info_path)
    config = parse_plot_info(info_path)

    generate_individual_plots(config, base_folder)
    #generate_combined_plots(config, base_folder)

if __name__ == "__main__":
    main()
