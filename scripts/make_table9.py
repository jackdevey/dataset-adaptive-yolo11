import json
from pathlib import Path

PSA_OUTPUT = Path("experiments/parameter_sensitivity_analysis/psa-output.json")

DATASETS = {
    "VD": "VisDrone-DET",
    "SDS": "SeaDronesSee",
    "KITTI": "KITTI",
    "humancar_50m": r"humancar\_50m",
    "LPR": "License Plate Rec.",
    "LPD": "Landing Pad Det.",
    "MP": "Medical Pills",
}

# Column order matches Table 6 / Table 9
CONDITIONS = [
    "baseline",
    "reference_-10%",
    "reference_+10%",
    "bandwidth_-10%",
    "bandwidth_+10%",
]

HEADER = r"""\begin{tabular}{ll|llll|l}
        \toprule
            \textbf{Dataset}
            & \textbf{Baseline}
            & $\boldsymbol{A^\ast-}\textbf{10}\boldsymbol{\%}$
            & $\boldsymbol{A^\ast+}\textbf{10}\boldsymbol{\%}$
            & $\boldsymbol{s-}\textbf{10}\boldsymbol{\%}$
            & $\boldsymbol{s+}\textbf{10}\boldsymbol{\%}$
            & \textbf{Baseline margin}\\
        \midrule"""

NAME_WIDTH = max(len(n) for n in DATASETS.values())


def check_entry(ds, cond, entry):
    """Recompute outcome and margin from the stored scores so the table
    cannot silently disagree with the underlying branch scores."""
    f = entry["feature_scores"]
    expected = {
        "A": f["P1"] + f["P2"] + f["P3"],
        "B": f["P2"] + f["P3"] + f["P4"],
        "C": f["P3"] + f["P4"] + f["P5"],
    }
    for b, score in expected.items():
        assert abs(score - entry["branch_scores"][b]) < 1e-6 * score, (
            f"{ds}/{cond}: branch score {b} inconsistent with feature scores"
        )

    ranked = sorted(entry["branch_scores"].items(), key=lambda kv: kv[1], reverse=True)
    (best_b, best), (_, second) = ranked[0], ranked[1]
    assert best_b == entry["outcome"], f"{ds}/{cond}: outcome mismatch"
    margin = (best - second) / best * 100
    assert abs(margin - entry["margin"]) < 1e-9, f"{ds}/{cond}: margin mismatch"


def branch(b, changed):
    cell = rf"$\lambda_{b}$"
    return rf"$\boldsymbol{{\lambda_{b}}}$" if changed else cell


def main():
    data = json.loads(PSA_OUTPUT.read_text(encoding="utf-8"))
    lines = [HEADER]

    for key, name in DATASETS.items():
        results = data[key]
        for cond in CONDITIONS:
            check_entry(key, cond, results[cond])

        baseline = results["baseline"]["outcome"]
        cells = [branch(baseline, False)]
        for cond in CONDITIONS[1:]:
            outcome = results[cond]["outcome"]
            cells.append(branch(outcome, outcome != baseline))

        margin = results["baseline"]["margin"]
        lines.append(
            f"            {name:<{NAME_WIDTH}} & "
            + " & ".join(cells)
            + rf" & {margin:.2f}\%\\"
        )

    lines.append(r"        \botrule")
    lines.append(r"        \end{tabular}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
