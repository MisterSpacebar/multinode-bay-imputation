"""Local desktop interface for the existing observed-only warning hindcasts.

No network access or model changes. Loads untracked local CSV outputs and calls
the same audited query functions as trustworthy.warning_dashboard. Tk is
imported only when launching the UI, so pure backend tests run headlessly.
"""
from __future__ import annotations

import argparse
import calendar
from bisect import bisect_left, bisect_right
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



def available_issue_dates(states: pd.DataFrame, windows: pd.DataFrame,
                          station: str, include_severe=False) -> dict[str, int]:
    """Only dates backed by eligible observed issue-day data.

    Counts DISTINCT stations, never duplicate 1/3/7-day horizon windows.
    Any station with an eligible Normal/Moderate day can contribute to a date;
    optional Severe days are inspectable as status only, not new-onset risks.
    Unknown, absent and QC-ineligible days are never selectable.
    """
    w = windows[["node", "issue_date", "origin_state", "status"]].copy()
    valid = (w.origin_state.isin(("Normal", "Moderate")) &
             w.status.ne("issue_qc_ineligible"))
    eligible = w.loc[valid, ["node", "issue_date"]].drop_duplicates()
    eligible["date"] = pd.to_datetime(eligible.issue_date, errors="raise")
    s = states.loc[states.state.isin(("Normal", "Moderate")),
                   ["node", "date"]].drop_duplicates()
    available = eligible[["node", "date"]].merge(
        s, on=["node", "date"], how="inner", validate="one_to_one")
    if include_severe:
        severe = states.loc[states.state.eq("Severe"), ["node", "date"]].drop_duplicates()
        available = pd.concat([available, severe], ignore_index=True).drop_duplicates()
    if station != ALL_STATIONS:
        available = available.loc[available.node.eq(station)]
    if available.empty:
        return {}
    counts = available.groupby("date").node.nunique().sort_index()
    return {day.strftime("%Y-%m-%d"): int(n) for day, n in counts.items()}


def available_months(date_counts: dict[str, int]) -> list[tuple[int, int]]:
    """Months with one or more selectable observed dates, in ascending order."""
    return sorted({(int(day[:4]), int(day[5:7])) for day in date_counts})


def adjacent_issue_date(dates: list[str], selected: str, direction: int) -> str | None:
    """Move to a real available date; skip empty calendar days and months."""
    if direction not in (-1, 1):
        raise ValueError("Date step must be -1 or 1")
    ascending = sorted(set(dates))
    if not ascending:
        return None
    if direction < 0:
        index = bisect_left(ascending, selected) - 1
        return ascending[index] if index >= 0 else None
    index = bisect_right(ascending, selected)
    return ascending[index] if index < len(ascending) else None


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
            self.include_severe = tk.BooleanVar(value=False)
            self.date_info = tk.StringVar(value="Available observed issue dates only")
            self.available_counts = {}
            self.calendar_popup = None
            self.calendar_month = None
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
            toolbar.pack(fill="x", pady=(0, 4))
            ttk.Label(toolbar, text="Station / selection").grid(
                row=0, column=0, sticky="w")
            self.station_box = ttk.Combobox(
                toolbar, textvariable=self.station, state="readonly", width=49)
            self.station_box.grid(row=1, column=0, sticky="ew", padx=(0, 12))
            self.station_box.bind("<<ComboboxSelected>>", self._station_changed)

            ttk.Label(toolbar, text="Recorded issue date").grid(
                row=0, column=1, columnspan=4, sticky="w")
            self.prev_date_btn = ttk.Button(
                toolbar, text="◀", width=3, command=lambda: self._step_date(-1))
            self.prev_date_btn.grid(row=1, column=1, padx=(0, 3))
            self.date_box = ttk.Entry(toolbar, textvariable=self.date,
                                      state="readonly", width=14)
            self.date_box.grid(row=1, column=2, sticky="ew")
            self.calendar_btn = ttk.Button(
                toolbar, text="Calendar…", command=self._open_calendar)
            self.calendar_btn.grid(row=1, column=3, padx=(3, 3))
            self.next_date_btn = ttk.Button(
                toolbar, text="▶", width=3, command=lambda: self._step_date(1))
            self.next_date_btn.grid(row=1, column=4, padx=(0, 12))
            self.go = ttk.Button(toolbar, text="Predict / hindcast",
                                 command=self._run_forecast, state="disabled")
            self.go.grid(row=1, column=5, padx=4, sticky="ew")
            toolbar.columnconfigure(0, weight=2)
            toolbar.columnconfigure(2, weight=1)
            options = ttk.Frame(frame)
            options.pack(fill="x", pady=(0, 7))
            self.severe_btn = ttk.Checkbutton(
                options, text="Include already-Severe dates (status only)",
                variable=self.include_severe, command=self._station_changed)
            self.severe_btn.pack(side="left", padx=(0, 14))
            ttk.Label(options, textvariable=self.date_info,
                      foreground="#375775").pack(side="left", padx=(0, 16))
            self.open_btn = ttk.Button(options, text="Open charts folder",
                                       command=self._open_charts)
            self.open_btn.pack(side="right", padx=4)
            self.charts_btn = ttk.Button(options, text="Generate charts",
                                         command=self._generate_charts,
                                         state="disabled")
            self.charts_btn.pack(side="right", padx=4)
            self.export_btn = ttk.Button(options, text="Export CSV",
                                         command=self._export, state="disabled")
            self.export_btn.pack(side="right", padx=4)
            self.reload_btn = ttk.Button(options, text="Reload data",
                                         command=self._start_load)
            self.reload_btn.pack(side="right", padx=4)

            ttk.Label(frame, textvariable=self.status_text,
                      foreground="#375775", wraplength=1100).pack(
                          fill="x", anchor="w", pady=(0, 9))
            self.metrics_row = ttk.Frame(frame)
            self.metrics_row.pack(fill="x", pady=(0, 9))
            self.metric_values = {}
            self.metric_descriptions = {}
            for i, horizon in enumerate(HORIZONS):
                card = ttk.LabelFrame(self.metrics_row,
                    text=f"Severe hypoxia within {horizon} day{'s' if horizon != 1 else ''}",
                    padding=(12, 7))
                card.grid(row=0, column=i, padx=(0 if i == 0 else 5, 5),
                          sticky="ew")
                self.metrics_row.columnconfigure(i, weight=1)
                number = tk.StringVar(value="—")
                detail = tk.StringVar(value="Choose a date and run a hindcast")
                ttk.Label(card, textvariable=number,
                          font=("Segoe UI", 18, "bold")).pack(anchor="w")
                ttk.Label(card, textvariable=detail,
                          foreground="#526574", wraplength=300).pack(anchor="w")
                self.metric_values[horizon] = number
                self.metric_descriptions[horizon] = detail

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
            self.station_box.configure(state="disabled")
            self.severe_btn.configure(state="disabled")
            self._refresh_date_controls(disabled=True)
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
            self.available_counts = available_issue_dates(
                self.data["states"], self.data["windows"],
                self.station.get(), self.include_severe.get())
            choices = sorted(self.available_counts)
            if self.date.get() not in self.available_counts:
                self.date.set(choices[-1] if choices else "")
            self._close_calendar()
            self._refresh_date_controls()
            self._clear_results()
            self._describe_available_date()
            if not self.busy:
                self.status_text.set("Station/date selection changed. "
                                     "Click Predict / hindcast to update the results.")

        def _describe_available_date(self):
            date = self.date.get()
            if not date or date not in self.available_counts:
                self.date_info.set("No eligible recorded issue dates for this selection")
                return
            count = self.available_counts[date]
            n_options = len(self.available_counts)
            label = "recorded" if self.include_severe.get() else "forecast-eligible"
            if self.station.get() == ALL_STATIONS:
                self.date_info.set(
                    f"{count} {label} station{'s' if count != 1 else ''} on {date}"
                    f" · {n_options} available dates")
            else:
                self.date_info.set(
                    f"{n_options} available dates ({label}; "
                    f"{min(self.available_counts)} to {max(self.available_counts)})")

        def _refresh_date_controls(self, disabled=False):
            valid = bool(self.available_counts) and not disabled
            self.calendar_btn.configure(state="normal" if valid else "disabled")
            selected = self.date.get()
            dates = list(self.available_counts)
            prev = adjacent_issue_date(dates, selected, -1)
            next_day = adjacent_issue_date(dates, selected, 1)
            self.prev_date_btn.configure(
                state="normal" if valid and prev else "disabled")
            self.next_date_btn.configure(
                state="normal" if valid and next_day else "disabled")
            if not disabled:
                self.go.configure(state="normal" if valid and not self.busy
                                  else "disabled")

        def _step_date(self, direction):
            option = adjacent_issue_date(
                list(self.available_counts), self.date.get(), direction)
            if option:
                self.date.set(option)
                self._refresh_date_controls()
                self._clear_results()
                self._describe_available_date()
                self.status_text.set("Date changed. Click Predict / hindcast "
                                     "to update the results.")

        def _clear_results(self):
            self.result = None
            self.export_btn.configure(state="disabled")
            for name, (tree, _) in self.tables.items():
                tree.delete(*tree.get_children())
            for horizon in HORIZONS:
                self.metric_values[horizon].set("—")
                self.metric_descriptions[horizon].set(
                    "Select a recorded date and run a hindcast")

        def _close_calendar(self):
            popup = self.calendar_popup
            self.calendar_popup = None
            if popup is not None and popup.winfo_exists():
                popup.destroy()

        def _open_calendar(self):
            if not self.available_counts or self.busy:
                return
            self._close_calendar()
            popup = tk.Toplevel(self)
            self.calendar_popup = popup
            popup.title("Select an available observation date")
            popup.resizable(False, False)
            popup.transient(self)
            popup.protocol("WM_DELETE_WINDOW", self._close_calendar)
            popup.bind("<Escape>", lambda _: self._close_calendar())
            selected = self.date.get()
            if selected:
                self.calendar_month = (int(selected[:4]), int(selected[5:7]))
            else:
                self.calendar_month = available_months(self.available_counts)[-1]
            self._draw_calendar()
            popup.update_idletasks()
            x = self.calendar_btn.winfo_rootx()
            y = self.calendar_btn.winfo_rooty() + self.calendar_btn.winfo_height()
            # Keep the month picker visible on a single laptop display.
            x = min(x, max(0, popup.winfo_screenwidth() -
                           popup.winfo_reqwidth() - 16))
            y = min(y, max(0, popup.winfo_screenheight() -
                           popup.winfo_reqheight() - 48))
            popup.geometry(f"+{x}+{y}")
            popup.focus_set()

        def _move_calendar_month(self, direction):
            months = available_months(self.available_counts)
            idx = months.index(self.calendar_month) + direction
            if 0 <= idx < len(months):
                self.calendar_month = months[idx]
                self._draw_calendar()

        def _draw_calendar(self):
            popup = self.calendar_popup
            if popup is None or not popup.winfo_exists():
                return
            for item in popup.winfo_children():
                item.destroy()
            months = available_months(self.available_counts)
            year, month = self.calendar_month
            idx = months.index(self.calendar_month)
            head = ttk.Frame(popup, padding=8)
            head.grid(row=0, column=0, columnspan=7, sticky="ew")
            ttk.Button(head, text="◀", width=3,
                       state="normal" if idx else "disabled",
                       command=lambda: self._move_calendar_month(-1)).pack(side="left")
            ttk.Label(head, text=f"{calendar.month_name[month]} {year}",
                      font=("Segoe UI", 12, "bold")).pack(
                          side="left", expand=True, padx=32)
            ttk.Button(head, text="▶", width=3,
                       state="normal" if idx < len(months)-1 else "disabled",
                       command=lambda: self._move_calendar_month(1)).pack(side="right")
            for col, name in enumerate(("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")):
                ttk.Label(popup, text=name, anchor="center", width=8).grid(
                    row=1, column=col, pady=(0, 4))
            for row, week in enumerate(calendar.monthcalendar(year, month), start=2):
                for col, day in enumerate(week):
                    if day == 0:
                        ttk.Label(popup, text=" ", width=8).grid(
                            row=row, column=col, padx=2, pady=2)
                        continue
                    stamp = f"{year:04d}-{month:02d}-{day:02d}"
                    count = self.available_counts.get(stamp)
                    # In all-station mode, second line shows the number of
                    # forecast-eligible stations on each calendar date.
                    caption = str(day)
                    if count and self.station.get() == ALL_STATIONS:
                        caption += f"\n{count} site{'s' if count != 1 else ''}"
                    btn = ttk.Button(popup, text=caption, width=9,
                          state="normal" if count else "disabled",
                          command=lambda d=stamp: self._choose_calendar_day(d))
                    btn.grid(row=row, column=col, padx=2, pady=2, sticky="nsew")
            info = ("Choose a highlighted day; disabled dates lack qualifying data."
                    if self.station.get() != ALL_STATIONS else
                    "Day labels show the number of stations with qualifying data.")
            ttk.Label(popup, text=info, foreground="#526574").grid(
                row=9, column=0, columnspan=7, sticky="w", padx=9, pady=(5, 10))

        def _choose_calendar_day(self, date):
            if date not in self.available_counts:
                return
            self.date.set(date)
            self._close_calendar()
            self._refresh_date_controls()
            self._clear_results()
            self._describe_available_date()
            self.status_text.set("Date selected. Click Predict / hindcast "
                                 "to update the results.")

        def _update_summary_cards(self, overview):
            if overview.empty:
                return
            for horizon in HORIZONS:
                column = f"risk_{horizon}d"
                if column not in overview:
                    continue
                risks = pd.to_numeric(overview[column], errors="coerce")
                eligible = int(risks.notna().sum())
                if len(overview) > 1:
                    self.metric_values[horizon].set(
                        f"{eligible} / {len(overview)} stations")
                    self.metric_descriptions[horizon].set(
                        "Station-specific risks in the overview below; "
                        "not a pooled bay-wide probability")
                elif eligible:
                    record = overview.iloc[0]
                    self.metric_values[horizon].set(f"{float(risks.iloc[0]):.1%}")
                    outcome = record.get(f"observed_severe_within_{horizon}d")
                    happened = ("Outcome unknown" if pd.isna(outcome) else
                                "Severe observed" if int(outcome) else
                                "No Severe observed")
                    model = record.get(f"model_{horizon}d", "")
                    self.metric_descriptions[horizon].set(
                        f"{model.replace('_', ' ').title()} · {happened}")
                else:
                    self.metric_values[horizon].set("Not available")
                    self.metric_descriptions[horizon].set(
                        str(overview.iloc[0].get("status", "No eligible forecast")))

        def _run_forecast(self):
            if self.data is None or self.busy:
                return
            try:
                date = _issue_date(self.date.get().strip())
                if date not in self.available_counts:
                    raise ValueError("Select a date with eligible observed data "
                                     "using the calendar.")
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
                    self.station_box.configure(state="readonly")
                    self.severe_btn.configure(state="normal")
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
                        self._update_summary_cards(overview)
                        self.status_text.set(
                            f"{self.date.get()} · {len(overview)} station(s) · "
                            f"{len(detailed)} model forecasts. "
                            "Outcomes are measured historical records, not predictors.")
                    elif kind == "charts":
                        self.status_text.set(f"Generated charts in {payload}")
                        messagebox.showinfo("Charts generated", f"Saved charts in:\n{payload}")
                    if self.data is not None:
                        self._refresh_date_controls()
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
