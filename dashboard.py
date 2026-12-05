import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="WOA Energy Management Dashboard",
    page_icon="⚡",
    layout="wide"
)

BASE = Path(__file__).resolve().parent

# ================= FILE LOADING =================
def find_file(filename):
    matches = list(BASE.rglob(filename))
    return matches[0] if matches else None

def load_csv(filename):
    path = find_file(filename)
    if path is None:
        return None
    return pd.read_csv(path)

summary = load_csv("summary_table.csv")
runs = load_csv("WOA_level_A_all_runs.csv")

# ================= STYLE =================
st.markdown("""
<style>
.stApp {
    background-color: #F2F5FA;
}
[data-testid="stSidebar"] {
    background-color: #142B45;
}
[data-testid="stSidebar"] * {
    color: white !important;
}
h1, h2, h3 {
    color: #17365D;
}
[data-testid="stMetric"] {
    background: white;
    padding: 15px;
    border-radius: 10px;
    border: 1px solid #DCE4EF;
}
</style>
""", unsafe_allow_html=True)

st.title("⚡ WOA Energy Management Dashboard")
st.caption(
    "Group 6 | Level A | AC/DC Hybrid Microgrid | "
    "4 Seasons | 30 Independent Runs"
)

if summary is None or runs is None:
    st.error(
        "Results files not found. Make sure both CSV files "
        "are inside the project folder."
    )
    st.stop()

# ================= VALIDATION =================
required_summary = [
    "season", "best", "mean", "worst", "std",
    "EPT_best", "ref_cost", "ref_EPT",
    "success_rate_pct", "mean_FEs_to_99_9",
    "max_FEs_to_99_9", "mean_time_s",
    "mean_FEs_used", "soc_viol_runs", "peak_import_max"
]

required_runs = [
    "group", "method", "level", "season", "run", "seed",
    "best_cost", "EPT", "FEs_used", "FEs_to_99.9",
    "time_s", "soc_violations", "peak_grid_import_kW",
    "convergence_curve"
]

missing_s = [c for c in required_summary if c not in summary.columns]
missing_r = [c for c in required_runs if c not in runs.columns]

if missing_s or missing_r:
    st.error(f"Missing summary columns: {missing_s}")
    st.error(f"Missing run columns: {missing_r}")
    st.stop()

# ================= SIDEBAR =================
st.sidebar.title("⚙️ Dashboard Controls")

seasons = ["Autumn", "Winter", "Summer", "Spring"]

selected_season = st.sidebar.selectbox(
    "Select Season",
    seasons
)

st.sidebar.markdown("---")
st.sidebar.subheader("Simulation Settings")
st.sidebar.write("Algorithm: WOA")
st.sidebar.write("Population: 20")
st.sidebar.write("Maximum FEs: 2000")
st.sidebar.write("Independent Runs: 30")
st.sidebar.write("Decision Variable: EPT")

s = summary[summary["season"] == selected_season].iloc[0]
run_data = runs[runs["season"] == selected_season].copy()

# ================= OVERVIEW =================
st.header("1. Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Best ECC", f"{s['best']:.2f}", "INR/day")
c2.metric("Optimal EPT", f"{s['EPT_best']:.4f}")
c3.metric("Success Rate", f"{s['success_rate_pct']:.1f}%")
c4.metric("SoC Violations", int(s["soc_viol_runs"]))

c5, c6, c7, c8 = st.columns(4)

c5.metric("Mean Runtime", f"{s['mean_time_s']:.4f} s")
c6.metric("Mean FEs Used", f"{s['mean_FEs_used']:.1f}")
c7.metric("Max FEs to 99.9%", int(s["max_FEs_to_99_9"]))
c8.metric("Peak Grid Import", f"{s['peak_import_max']:.2f} kW")

st.markdown("---")

# ================= TABS =================
tabs = st.tabs([
    "Seasonal Analysis",
    "Convergence",
    "Statistical Analysis",
    "Battery & Grid",
    "Paper Comparison",
    "Performance",
    "Reports & Data"
])

# ================= TAB 1: SEASONAL =================
with tabs[0]:
    st.header("2. Seasonal Analysis")

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(summary["season"], summary["best"])
    ax.set_ylabel("Best ECC (INR/day)")
    ax.set_title("WOA Best Cost Across Four Seasons")
    ax.grid(axis="y", alpha=0.25)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Seasonal Results")
    st.dataframe(summary, use_container_width=True, hide_index=True)

    st.subheader("Best Cost Comparison")
    st.bar_chart(summary.set_index("season")["best"])

# ================= TAB 2: CONVERGENCE =================
with tabs[1]:
    st.header("3. WOA Convergence Analysis")

    curves = []

    for _, row in run_data.iterrows():
        try:
            values = [
                float(x)
                for x in str(row["convergence_curve"]).split(";")
                if x.strip()
            ]
            if values:
                curves.append(values)
        except (ValueError, TypeError):
            continue

    if curves:
        min_len = min(len(c) for c in curves)
        arr = np.array([c[:min_len] for c in curves])

        mean_curve = arr.mean(axis=0)
        std_curve = arr.std(axis=0)
        x = np.arange(len(mean_curve))

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(x, mean_curve, linewidth=2, label="Mean convergence")
        ax.fill_between(
            x,
            mean_curve - std_curve,
            mean_curve + std_curve,
            alpha=0.2,
            label="± Standard deviation"
        )
        ax.set_xlabel("Iteration")
        ax.set_ylabel("ECC (INR/day)")
        ax.set_title(f"{selected_season} - WOA Convergence")
        ax.legend()
        ax.grid(alpha=0.25)
        st.pyplot(fig)
        plt.close(fig)

        st.metric("Number of Runs Used", len(curves))
    else:
        st.warning("Convergence data is unavailable.")

    st.info(
        "The convergence curve shows the best objective value "
        "recorded during WOA iterations."
    )

# ================= TAB 3: STATISTICS =================
with tabs[2]:
    st.header("4. Statistical Analysis")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.boxplot(run_data["best_cost"].astype(float))
    ax.set_ylabel("ECC (INR/day)")
    ax.set_title(f"{selected_season} - 30 Independent Runs")
    ax.grid(axis="y", alpha=0.25)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Run Statistics")
    st.dataframe(
        run_data["best_cost"].astype(float).describe().to_frame(),
        use_container_width=True
    )

    st.subheader("All Runs")
    columns = [
        "run", "seed", "best_cost", "EPT",
        "FEs_used", "FEs_to_99.9", "time_s"
    ]
    st.dataframe(
        run_data[columns],
        use_container_width=True,
        hide_index=True
    )

# ================= TAB 4: BATTERY & GRID =================
with tabs[3]:
    st.header("5. Battery & Grid Operation")

    image_name = f"operation_{selected_season.lower()}.png"
    image_path = find_file(image_name)

    if image_path:
        st.image(
            str(image_path),
            caption=f"{selected_season} - Best WOA Run Operation",
            use_container_width=True
        )
    else:
        st.warning(f"Operation plot not found: {image_name}")

    st.subheader("Operating Parameters")
    a, b, c = st.columns(3)
    a.metric("Battery Capacity", "600 kWh")
    b.metric("Battery Power Limit", "150 kW")
    c.metric("SoC Limits", "20% - 90%")

    st.markdown("""
    **Operation plot contains:**
    - Electricity price and EPT threshold
    - Load and PV generation
    - Battery charging and discharging power
    - Battery State of Charge (SoC)
    - Grid power import/export
    """)

# ================= TAB 5: PAPER COMPARISON =================
with tabs[4]:
    st.header("6. Comparison with Research Paper")

    paper = pd.DataFrame({
        "Season": ["Autumn", "Winter", "Summer", "Spring"],
        "Paper EPT": [7.3166, 7.0423, 8.1729, 6.9894],
        "WOA EPT": [6.7717, 7.0016, 8.1623, 7.0016],
        "Paper ECC": [3954.17, 1897.40, 4718.79, 2226.03],
        "WOA ECC": [3720.4269, 1872.3925, 4737.6385, 2136.7381]
    })

    paper["ECC Difference (%)"] = (
        (paper["WOA ECC"] - paper["Paper ECC"])
        / paper["Paper ECC"] * 100
    )

    st.dataframe(paper, use_container_width=True, hide_index=True)

    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(4)
    width = 0.35

    ax.bar(
        x - width / 2,
        paper["Paper ECC"],
        width,
        label="Research Paper"
    )
    ax.bar(
        x + width / 2,
        paper["WOA ECC"],
        width,
        label="WOA"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(paper["Season"])
    ax.set_ylabel("ECC (INR/day)")
    ax.set_title("Research Paper vs WOA Cost Comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "The seasonal input profiles were digitized from figures "
        "in the research paper. Numerical differences may result "
        "from digitization and approximation."
    )

# ================= TAB 6: PERFORMANCE =================
with tabs[5]:
    st.header("7. Algorithm Performance")

    p1, p2, p3 = st.columns(3)
    p1.metric("Average Runtime", f"{s['mean_time_s']:.4f} s")
    p2.metric("Average FEs Used", f"{s['mean_FEs_used']:.1f}")
    p3.metric(
        "Average FEs to 99.9%",
        f"{s['mean_FEs_to_99_9']:.1f}"
    )

    st.subheader("Runtime Across Seasons")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(summary["season"], summary["mean_time_s"])
    ax.set_ylabel("Runtime (seconds)")
    ax.set_title("Average WOA Runtime")
    ax.grid(axis="y", alpha=0.25)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Fitness Evaluations Across Seasons")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(summary["season"], summary["mean_FEs_used"])
    ax.axhline(
        2000,
        linestyle="--",
        label="Maximum FEs = 2000"
    )
    ax.set_ylabel("Fitness Evaluations")
    ax.set_title("Average FEs Used")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    st.pyplot(fig)
    plt.close(fig)

# ================= TAB 7: REPORTS & DATA =================
with tabs[6]:
    st.header("8. Reports & Data")

    st.subheader("Summary Table")
    st.dataframe(summary, use_container_width=True, hide_index=True)

    st.download_button(
        "Download Summary CSV",
        summary.to_csv(index=False).encode("utf-8"),
        "summary_table.csv",
        "text/csv"
    )

    st.subheader("All 120 WOA Runs")

    st.download_button(
        "Download All Runs CSV",
        runs.to_csv(index=False).encode("utf-8"),
        "WOA_level_A_all_runs.csv",
        "text/csv"
    )

    display_columns = [
        "season", "run", "seed", "best_cost", "EPT",
        "FEs_used", "time_s", "soc_violations",
        "peak_grid_import_kW"
    ]

    st.dataframe(
        runs[display_columns],
        use_container_width=True,
        hide_index=True
    )

# ================= FOOTER =================
st.markdown("---")
st.caption(
    "Group 6 | WOA-Based Energy Management Optimization | Level A"
)