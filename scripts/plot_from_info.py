import os
import sys
import configparser
import pandas as pd
import matplotlib.pyplot as plt

# === Enable LaTeX Rendering for PDF output ===
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.size": 11,
    "text.latex.preamble": r"""
        \usepackage{amsmath}
        \usepackage{bm}
    """,
})


def parse_plot_info(filepath):
    config = configparser.ConfigParser()
    config.read(filepath)
    return config


def get_latex_label(field):
    field = field.lower()
    if field == "fitness":
        return r"$\widetilde{F}(\mathbf{z}_k)$"
    elif field == "gradnorm":
        return r"$\left| \left| \overline{\nabla} \widetilde{F}(\mathbf{z}_k) \right| \right|_2$"
    elif field == "time":
        return r"Iteration Time (s)"
    elif field == "solvercalls":
        return r"Number of Solver Calls"
    elif field == "adjointcalls":
        return r"Number of Adjoint Calls"
    else:
        return field


def get_combined_title(config):
    if "Info" not in config:
        return ""
    info = config["Info"]

    def sci(val):
        try:
            f = float(val)
            coeff, exp = f"{f:.4e}".split("e")
            exp = int(exp)
            return rf"{coeff} \times 10^{{{exp}}}"
        except:
            return "?"

    t = sci(info.get("t", ""))
    tauPsi = sci(info.get("tauPsiInit", ""))
    tauR = sci(info.get("tauRInit", ""))
    epsOpt = sci(info.get("epsOpt", ""))
    return (
    r"$\textbf{Optimization Settings:} \quad "
    + fr"t = {t}, \; "
    + r"\tau_\Psi = " + fr"{tauPsi}, \; "
    + r"\tau_R = " + fr"{tauR}, \; "
    + r"\varepsilon = " + f"{epsOpt}" + "$")

    # return (
    #     r"$\textbf{Optimization Settings:} \quad "
    #     + f"t = {t}, \; "
    #     + r"\tau_\Psi = " + f"{tauPsi}, \; "
    #     + r"\tau_R = " + f"{tauR}, \; "
    #     + r"\varepsilon = " + f"{epsOpt}" + "$"
    # )


def read_history_csv(path):
    # Step 1: Read all lines manually
    with open(path, 'r') as f:
        lines = f.readlines()

    # Step 2: Filter out metadata lines and strip newline characters
    data_lines = [line.strip() for line in lines if not line.startswith("#") and line.strip()]

    # Step 3: Load into pandas using comma as separator
    from io import StringIO
    csv_content = "\n".join(data_lines)
    df = pd.read_csv(StringIO(csv_content))

    return df



def generate_combined_plots(config, base_folder):
    if not config.getboolean("Info", "history", fallback=True):
        print("ℹ️  Skipping combined plots: history not enabled.")
        return

    fig, axs = plt.subplots(2, 2, figsize=(9, 6))
    axs = axs.flatten()

    order = [
        ("Fitness", "line", "y"),
        ("GradNorm", "line", "y"),
        ("SolverCalls", "dot", ""),
        ("AdjointCalls", "dot", "")
    ]

    for idx, (section, plot_type, logscale) in enumerate(order):
        if section not in config:
            continue

        source = config[section].get("source", "status.csv")
        source_path = os.path.join(base_folder, source)
        df = read_history_csv(source_path)
        if df is None or config[section].get("x") not in df or config[section].get("y") not in df:
            print(f"⚠️ Required columns [{config[section].get('x')}, {config[section].get('y')}] not found in {source_path}")
            continue

        x = config[section].get("x")
        y = config[section].get("y")
        xlabel = r"$k$" if x.lower() == "iter" else config[section].get("xlabel", x)
        ylabel = get_latex_label(y)
        title = config[section].get("title", f"{y} vs {x}")

        ax = axs[idx]
        if plot_type == "line":
            ax.plot(df[x], df[y], linewidth=1.5)
        elif plot_type == "dot":
            ax.plot(df[x], df[y], 'o', markersize=3)

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)

        if logscale == "y":
            ax.set_yscale("log")
        elif logscale == "x":
            ax.set_xscale("log")

        ax.grid(True, which='both', linestyle='--', linewidth=0.5)

    fig.suptitle(get_combined_title(config), fontsize=11, y=1.03)
    plt.tight_layout()

    pdf_path = os.path.join(base_folder, "summary_plots.pdf")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.savefig(pdf_path.replace(".pdf", ".png"), dpi=300, bbox_inches="tight")
    plt.close()

    print(f"📄 Saved combined summary plot to: {pdf_path}")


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
        if df is None or config[section].get("x") not in df or config[section].get("y") not in df:
            print(f"⚠️ Required columns [{config[section].get('x')}, {config[section].get('y')}] not found in {source_path}")
            continue

        x = config[section].get("x")
        y = config[section].get("y")
        xlabel = r"$k$" if x.lower() == "iter" else config[section].get("xlabel", x)
        ylabel = get_latex_label(y)
        title = config[section].get("title", f"{y} vs {x}")
        logscale = config[section].get("logscale", "")
        plot_type = config[section].get("type", "line")
        save_as = config[section].get("save_as", f"{y}.pdf")

        plt.figure(figsize=(4.5, 3.0))

        if plot_type == "line":
            plt.plot(df[x], df[y], linewidth=1.5)
        elif plot_type == "bar":
            plt.bar(df[x], df[y])
        elif plot_type == "dot":
            plt.plot(df[x], df[y], 'o', markersize=3)
        else:
            print(f"⚠️ Unsupported plot type '{plot_type}' in section [{section}]")
            continue

        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.title(title, fontsize=10)

        if logscale == "y":
            plt.yscale("log")
        elif logscale == "x":
            plt.xscale("log")

        if config[section].getboolean("grid", fallback=True):
            plt.grid(True, which='both', linestyle='--', linewidth=0.5)

        plt.tight_layout()
        out_path = os.path.join(base_folder, save_as)
        plt.savefig(out_path)
        plt.savefig(out_path.replace(".pdf", ".png"), dpi=300)
        plt.close()

        print(f"📄 Saved plot to: {out_path}")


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
    generate_combined_plots(config, base_folder)


if __name__ == "__main__":
    main()
