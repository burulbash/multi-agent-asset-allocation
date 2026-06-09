from __future__ import annotations

from pathlib import Path

import streamlit as st

from mas_stock_agents.dashboard.components import drawdown_chart, metric_cards, nav_chart, weights_heatmap
from mas_stock_agents.dashboard.loaders import find_latest_run, list_runs, load_curve, load_table
from mas_stock_agents.dashboard.run_manager import start_experiment, stop_run


def _session_run():
    return st.session_state.get("managed_run")


def main() -> None:
    st.set_page_config(page_title="MAS portfolio experiments", layout="wide")
    st.title("Portfolio allocation experiments")

    with st.sidebar:
        st.header("Run")
        config_options = [
            Path("configs/quick_smoke.yaml"),
            Path("configs/ranking_smoke.yaml"),
            Path("configs/full_experiment.yaml"),
            Path("configs/sample_full_methods.yaml"),
            Path("configs/ablation.yaml"),
        ]
        config = st.selectbox("Config", config_options, format_func=str)
        data_path_text = st.text_input("Dataset override", "")
        output_text = st.text_input("Output root", "outputs/runs")
        st.checkbox("Enable diagnostics in config file only", value=False, disabled=True)
        col_a, col_b = st.columns(2)
        if col_a.button("Start run", type="primary"):
            data_override = Path(data_path_text) if data_path_text.strip() else None
            output_override = Path(output_text) if output_text.strip() else None
            st.session_state["managed_run"] = start_experiment(Path(config), data_override, output_override)
        if col_b.button("Stop run"):
            run = _session_run()
            if run is not None:
                stop_run(run)

    run = _session_run()
    if run is not None:
        status = "running" if run.running else ("finished" if run.returncode == 0 else "failed")
        st.caption(f"Current process: {status}")
        with st.expander("Live log", expanded=run.running):
            st.code("\n".join(run.log_lines[-300:]) or "Waiting for output...")
        if run.running:
            st.rerun()

    runs = list_runs("outputs/runs")
    latest = find_latest_run("outputs/runs")
    selected = st.selectbox("Available runs", runs, index=0 if latest else None, format_func=lambda p: p.name) if runs else None
    if selected is None:
        st.info("No generated runs found. Start quick_smoke from the sidebar.")
        return

    clean = load_table(selected, "main_leaderboard_clean.csv")
    diagnostic = load_table(selected, "diagnostic_upper_bounds.csv")
    all_methods = load_table(selected, "all_methods_with_metadata.csv")
    nav = load_curve(selected, "nav_curves.csv")
    dd = load_curve(selected, "drawdown_curves.csv")
    weights = load_curve(selected, "weights_long.csv")

    metric_cards(clean)
    tabs = st.tabs(["Clean", "Diagnostic", "Controllers", "Risk", "Robustness", "Logs", "Config"])
    with tabs[0]:
        st.dataframe(clean, use_container_width=True)
        nav_chart(nav[nav["method"].isin(clean["method"])] if not clean.empty and not nav.empty else nav)
    with tabs[1]:
        st.dataframe(diagnostic, use_container_width=True)
    with tabs[2]:
        st.dataframe(all_methods, use_container_width=True)
        weights_heatmap(weights)
    with tabs[3]:
        drawdown_chart(dd)
        st.dataframe(load_table(selected, "bootstrap_confidence_intervals.csv"), use_container_width=True)
        st.dataframe(load_table(selected, "yearly_returns.csv"), use_container_width=True)
    with tabs[4]:
        for name in ["ranking_agent_metrics.csv", "marl_results_by_seed.csv", "random_simplex_validated_trials.csv"]:
            st.subheader(name)
            st.dataframe(load_table(selected, name), use_container_width=True)
    with tabs[5]:
        log_path = selected / "logs" / "run.log"
        st.code(log_path.read_text(encoding="utf-8")[-20000:] if log_path.exists() else "No run.log")
    with tabs[6]:
        cfg = selected / "resolved_config.yaml"
        meta = selected / "run_metadata.json"
        st.code(cfg.read_text(encoding="utf-8") if cfg.exists() else "No resolved config")
        st.code(meta.read_text(encoding="utf-8") if meta.exists() else "No metadata")


if __name__ == "__main__":
    main()
