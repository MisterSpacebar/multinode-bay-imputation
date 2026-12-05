"""Local desktop interface for the existing observed-only warning hindcasts.

No network access or model changes. Loads untracked local CSV outputs and calls
the same audited query functions as trustworthy.warning_dashboard. Tk is
imported only when launching the UI, so pure backend tests run headlessly.
"""
from __future__ import annotations

import argparse
import math
import os
import queue
import re
import threading
from pathlib import Path

import pandas as pd

from trustworthy.environmental_gam import prepare_daily
from trustworthy.transition_warning import HORIZONS, ENV_FEATURES, prepare_states, validate_transitions
from trustworthy.warning_dashboard import (
    BEST_MODEL, all_stations_date_query, calibration_table, checked_predictions,
    latest_snapshot, make_figures, observed_future, query_forecast, threshold_sweep,
)

ALL_STATIONS = "All stations (same date)"
DATA_FILES = {
    "daily": "trustworthy_outputs/daily_targets.csv",
    "states": "trustworthy_outputs/episode_dynamics/station_day_states.csv",
    "transitions": "trustworthy_outputs/episode_dynamics/observed_transitions.csv",
    "windows": "trustworthy_outputs/transition_warning/warning_windows.csv",
    "predictions": "trustworthy_outputs/transition_warning/hindcast_predictions.csv",
}
SUMMARY_FIELDS = ("node", "issue_date", "current_state", "status", "risk_1d",
                  "risk_3d", "risk_7d", "observed_severe_within_1d",
                  "observed_severe_within_3d", "observed_severe_within_7d")
MODEL_FIELDS = ("node", "horizon_days", "model", "probability", "alert_level",
                "historical_outcome", "status", "source")
ACTUAL_FIELDS = ("node", "date", "day_ahead", "observed_state",
                 "observed_min_do_mgL", "record_available")


def data_paths(root: Path) -> dict[str, Path]:
    """Paths are anchored to the repo, not to the launcher's current directory."""
    return {name: root / relative for name, relative in DATA_FILES.items()}


def load_data(root: Path) -> dict:
    paths = data_paths(Path(root))
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Required observed-only output files are missing:\n" +
            "\n".join(missing) +
            "\n\nGenerate the Phase 2 and Phase 5 CSVs first (see "
            "trustworthy/WARNING_DASHBOARD.md).")
    raw = {name: pd.read_csv(path) for name, path in paths.items()}
    raw["predictions"] = checked_predictions(raw["predictions"])
    raw["states"] = prepare_states(raw["states"])
    raw["transitions"] = validate_transitions(raw["transitions"], raw["states"])
    # Preserve the raw daily table; the existing backend validates and
    # coverage-gates it on use. Do not pre-fill unknown future observations.
    prepare_daily(raw["daily"])
    required = {"node", "issue_date", "window_end", "horizon_days",
                "status", "origin_state", "label", *ENV_FEATURES}
    if not required.issubset(raw["windows"]):
        raise ValueError("warning_windows.csv lacks required columns: " +
                         str(sorted(required - set(raw["windows"]))))
    return raw


def station_dates(states: pd.DataFrame, station: str) -> list[str]:
    """Return observed station dates (including Severe/Unknown for honest status)."""
    if station != ALL_STATIONS:
        rows = states.loc[states.node.eq(station)]
    else:
        rows = states
    return sorted(rows.date.dt.strftime("%Y-%m-%d").unique(), reverse=True)


def _issue_date(text: str) -> str:
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        raise ValueError("Date must be YYYY-MM-DD, e.g. 2025-07-15.")
    timestamp = pd.Timestamp(text)
    return timestamp.date().isoformat()


def single_station_query(data: dict, station: str, date: str):
    """Same as console query, shaped as a one-station summary and detail tables."""
    date = _issue_date(date)
    states = data["states"]
    if station not in set(states.node):
        raise ValueError(f"Unknown station: {station}")
    on_day = states.loc[states.node.eq(station) &
                        states.date.eq(pd.Timestamp(date))]
    state = on_day.state.iloc[0] if len(on_day) else "No observation"
    status = {"No observation": "no_observation_on_date",
              "Unknown": "unknown_issue_state",
              "Severe": "already_severe"}.get(state, "eligible")
    model_rows = pd.DataFrame()
    if status == "eligible":
        model_rows = query_forecast(data["windows"], data["transitions"],
                                    data["predictions"], station, date)
        if model_rows.empty:
            status = "insufficient_history_or_features"
    row = dict(node=station, issue_date=date, current_state=state, status=status)
    for horizon in HORIZONS:
        row[f"risk_{horizon}d"] = float("nan")
        row[f"model_{horizon}d"] = ""
        row[f"forecast_source_{horizon}d"] = ""
        row[f"observed_severe_within_{horizon}d"] = float("nan")
        if status != "eligible":
            continue
        w = data["windows"].copy()
        w["issue_date"] = pd.to_datetime(w.issue_date)
        eligible = w.loc[w.node.eq(station) &
                         w.issue_date.eq(pd.Timestamp(date)) &
                         w.horizon_days.eq(horizon)]
        if len(eligible) == 1 and eligible.iloc[0].status == "evaluable":
            row[f"observed_severe_within_{horizon}d"] = int(eligible.iloc[0].label)
        candidate = model_rows.loc[model_rows.horizon_days.eq(horizon)]
        selected = candidate.loc[candidate.model.eq(BEST_MODEL[horizon])]
        if selected.empty:
            selected = candidate.loc[candidate.model.eq("markov")]
        if not selected.empty:
            result = selected.iloc[0]
            row[f"risk_{horizon}d"] = float(result.probability)
            row[f"model_{horizon}d"] = result.model
            row[f"forecast_source_{horizon}d"] = result.source
    actual = observed_future(states, data["daily"], station, date)
    return pd.DataFrame([row]), model_rows, actual


def run_query(data: dict, station: str, date: str):
    """Never uses any post-issue observations to fit or select predictors."""
    date = _issue_date(date)
    if station == ALL_STATIONS:
        return all_stations_date_query(
            data["windows"], data["transitions"], data["predictions"],
            data["states"], data["daily"], date)
    return single_station_query(data, station, date)


def display_value(column: str, value) -> str:
    if value is None or pd.isna(value) or str(value).strip() == "":
        return "Unknown" if column.startswith("observed_") else "—"
    if column.startswith("risk_") or column == "probability":
        return f"{float(value):.1%}"
    if column.startswith("observed_severe_within_") or column == "historical_outcome":
        return "Yes" if int(value) == 1 else "No"
    if column == "observed_min_do_mgL":
        return f"{float(value):.2f}"
    if isinstance(value, (float, int)) and column in ("day_ahead", "horizon_days"):
        return str(int(value))
    return str(value)


def save_tables(folder: Path, summary, models, actual):
    """Save the GUI result, not overwriting the original CLI hindcast outputs."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, frame in (("viewer_station_summary.csv", summary),
                        ("viewer_model_comparison.csv", models),
                        ("viewer_observed_future.csv", actual)):
        frame.to_csv(folder / name, index=False)


def main():
    parser = argparse.ArgumentParser(description="Local desktop viewer for hypoxia forecasts")
    parser.add_argument("--repo-root", type=Path,
                        default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    try:
        import tkinter as tk
        from tkinter import ttk, messagebox, filedialog
    except ImportError as exc:
        raise RuntimeError("Tkinter is required for the desktop viewer.") from exc

    class Viewer(tk.Tk):
        def __init__(self):
            super().__init__()
            self.title("Biscayne Bay | Hypoxia warning viewer")
            self.geometry("1250x785")
            self.minsize(980, 600)
            self.repo_root = args.repo_root
            self.data = None
            self.result = None
            self.messages = queue.Queue()
            self.busy = False
            self.station = tk.StringVar(value=ALL_STATIONS)
            self.date = tk.StringVar()
            self.status_text = tk.StringVar(value="Loading local prediction data…")
            self._make_layout(ttk)
            self.after(100, self._poll_messages)
            self._start_load()

        def _make_layout(self, ttk):
            frame = ttk.Frame(self, padding=16)
            frame.pack(fill="both", expand=True)
            ttk.Label(frame, text="North Biscayne Bay · Hypoxia warnings",
                      font=("Segoe UI", 18, "bold")).pack(anchor="w")
            ttk.Label(frame, text="End-of-day research hindcasts only — not live monitoring. "
                      "DO-history selected for 1/3 days; Markov for 7 days.",
                      foreground="#555555").pack(anchor="w", pady=(2, 14))
            toolbar = ttk.Frame(frame)
            toolbar.pack(fill="x", pady=(0, 10))
            ttk.Label(toolbar, text="Station").grid(row=0, column=0, sticky="w")
            self.station_box = ttk.Combobox(toolbar, textvariable=self.station,
                                            state="readonly", width=49)
            self.station_box.grid(row=1, column=0, sticky="ew", padx=(0, 12))
            self.station_box.bind("<<ComboboxSelected>>", self._station_changed)
            ttk.Label(toolbar, text="Issue date (YYYY-MM-DD)").grid(row=0, column=1, sticky="w")
            self.date_box = ttk.Combobox(toolbar, textvariable=self.date, width=17)
            self.date_box.grid(row=1, column=1, sticky="ew", padx=(0, 12))
            self.date_box.bind("<Return>", lambda _: self._run_forecast())
            self.go = ttk.Button(toolbar, text="Predict / hindcast",
                                 command=self._run_forecast, state="disabled")
            self.go.grid(row=1, column=2, padx=4)
            self.reload_btn = ttk.Button(toolbar, text="Reload data",
                                         command=self._start_load)
            self.reload_btn.grid(row=1, column=3, padx=4)
            self.export_btn = ttk.Button(toolbar, text="Export CSV",
                                         command=self._export, state="disabled")
            self.export_btn.grid(row=1, column=4, padx=4)
            self.charts_btn = ttk.Button(toolbar, text="Generate charts",
                                         command=self._generate_charts, state="disabled")
            self.charts_btn.grid(row=1, column=5, padx=4)
            self.open_btn = ttk.Button(toolbar, text="Open charts folder",
                                       command=self._open_charts)
            self.open_btn.grid(row=1, column=6, padx=4)
            toolbar.columnconfigure(0, weight=2)
            ttk.Label(frame, textvariable=self.status_text,
                      foreground="#375775", wraplength=1100).pack(
                          fill="x", anchor="w", pady=(0, 9))
            self.book = ttk.Notebook(frame)
            self.book.pack(fill="both", expand=True)
            self.tables = {}
            sheets = (
                ("Station overview", SUMMARY_FIELDS),
                ("All model probabilities", MODEL_FIELDS),
                ("Recorded next 7 days", ACTUAL_FIELDS),
            )
            for title, columns in sheets:
                page = ttk.Frame(self.book, padding=8)
                self.book.add(page, text=title)
                table_frame = ttk.Frame(page)
                table_frame.pack(fill="both", expand=True)
                tree = ttk.Treeview(table_frame, columns=columns,
                                    show="headings", selectmode="browse")
                for col in columns:
                    tree.heading(col, text=col.replace("_", " ").title())
                    width = 205 if col in ("node", "source", "status") else 145
                    tree.column(col, width=width, minwidth=80, anchor="w")
                vscroll = ttk.Scrollbar(table_frame, orient="vertical",
                                        command=tree.yview)
                hscroll = ttk.Scrollbar(table_frame, orient="horizontal",
                                        command=tree.xview)
                tree.configure(yscrollcommand=vscroll.set,
                               xscrollcommand=hscroll.set)
                table_frame.rowconfigure(0, weight=1)
                table_frame.columnconfigure(0, weight=1)
                tree.grid(row=0, column=0, sticky="nsew")
                vscroll.grid(row=0, column=1, sticky="ns")
                hscroll.grid(row=1, column=0, sticky="ew")
                self.tables[title] = (tree, columns)
            ttk.Label(frame, text="A probability means Severe DO (<2 mg/L) at least once "
                      "within the next 1/3/7 days. Unknown observations are never treated "
                      "as a negative event; an already-Severe station has no new-onset forecast.",
                      foreground="#666666", wraplength=1150).pack(
                          anchor="w", pady=(10, 0))

        def _work(self, kind, fn):
            if self.busy:
                return
            self.busy = True
            self.go.configure(state="disabled")
            self.reload_btn.configure(state="disabled")
            self.charts_btn.configure(state="disabled")
            self.status_text.set({
                "load": "Loading and validating local CSVs…",
                "query": "Calculating historical predictions (all-station fits may take longer)…",
                "charts": "Rendering existing hindcast charts…",
            }[kind])
            def runner():
                try:
                    self.messages.put((kind, fn(), None))
                except Exception as err:
                    self.messages.put((kind, None, err))
            threading.Thread(target=runner, daemon=True).start()

        def _start_load(self):
            self._work("load", lambda: load_data(self.repo_root))

        def _station_changed(self, _event=None):
            if self.data is None:
                return
            options = station_dates(self.data["states"], self.station.get())
            self.date_box.configure(values=options)
            if options and self.date.get() not in options:
                self.date.set(options[0])

        def _run_forecast(self):
            if self.data is None or self.busy:
                return
            try:
                date = _issue_date(self.date.get().strip())
            except (ValueError, TypeError) as exc:
                messagebox.showerror("Invalid date", str(exc))
                return
            station = self.station.get()
            self._work("query", lambda: run_query(self.data, station, date))

        def _generate_charts(self):
            if self.data is None or self.busy:
                return
            figures = self.repo_root / "trustworthy_outputs/transition_warning/dashboard/figures"
            def build():
                p = self.data["predictions"]
                sweep = threshold_sweep(p)
                calibration = calibration_table(p)
                make_figures(p, sweep, calibration, self.data["daily"],
                             self.data["states"], figures)
                if not figures.is_dir() or not list(figures.glob("*.png")):
                    raise RuntimeError("No PNG files generated. Is matplotlib installed?")
                return figures
            self._work("charts", build)

        def _poll_messages(self):
            try:
                while True:
                    kind, payload, error = self.messages.get_nowait()
                    self.busy = False
                    self.reload_btn.configure(state="normal")
                    if error is not None:
                        self.status_text.set(f"{kind.capitalize()} failed: {error}")
                        messagebox.showerror("Warning viewer", str(error))
                    elif kind == "load":
                        self.data = payload
                        names = [ALL_STATIONS] + sorted(payload["states"].node.unique())
                        self.station_box.configure(values=names)
                        if self.station.get() not in names:
                            self.station.set(ALL_STATIONS)
                        self._station_changed()
                        self.status_text.set(f"Loaded {len(names)-1} stations. "
                            "Select a historical issue date and click Predict / hindcast.")
                    elif kind == "query":
                        self.result = payload
                        for title, df in zip(self.tables, payload):
                            self._fill_table(title, df)
                        self.export_btn.configure(state="normal")
                        overview, detailed, actual = payload
                        self.status_text.set(
                            f"{self.date.get()} · {len(overview)} station(s) · "
                            f"{len(detailed)} model forecasts. "
                            "Outcomes are measured historical records, not predictors.")
                    elif kind == "charts":
                        self.status_text.set(f"Generated charts in {payload}")
                        messagebox.showinfo("Charts generated", f"Saved charts in:\n{payload}")
                    if self.data is not None:
                        self.go.configure(state="normal")
                        self.charts_btn.configure(state="normal")
            except queue.Empty:
                pass
            if self.winfo_exists():
                self.after(100, self._poll_messages)

        def _fill_table(self, name, frame):
            tree, columns = self.tables[name]
            tree.delete(*tree.get_children())
            for values in frame.reindex(columns=columns).itertuples(index=False, name=None):
                formatted = tuple(display_value(c, v) for c, v in zip(columns, values))
                tree.insert("", "end", values=formatted)

        def _export(self):
            if self.result is None:
                return
            folder = filedialog.askdirectory(
                title="Export forecast and recorded-outcome CSVs",
                initialdir=str(self.repo_root / "trustworthy_outputs"))
            if folder:
                try:
                    save_tables(Path(folder), *self.result)
                except OSError as exc:
                    messagebox.showerror("Export failed", str(exc))
                else:
                    self.status_text.set(f"Exported 3 CSV files to {folder}")

        def _open_charts(self):
            figures = self.repo_root / "trustworthy_outputs/transition_warning/dashboard/figures"
            if not figures.is_dir():
                messagebox.showinfo("No charts found",
                                    "Click 'Generate charts' first.")
                return
            try:
                if os.name == "nt":
                    os.startfile(str(figures))
                else:
                    import subprocess
                    subprocess.Popen(["xdg-open", str(figures)])
            except (OSError, FileNotFoundError) as exc:
                messagebox.showerror("Open charts failed", str(exc))

    app = Viewer()
    app.mainloop()


if __name__ == "__main__":
    main()
