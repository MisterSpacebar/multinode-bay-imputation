"""Headless tests for local GUI backend (no Tk display required)."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from trustworthy.warning_viewer import (
    ALL_STATIONS, _issue_date, data_paths, display_value, run_query,
    save_tables, single_station_query, station_dates, available_issue_dates,
    available_months, adjacent_issue_date,
)
from trustworthy.tests.test_warning_dashboard import (
    example_predictions, simple_windows, synthetic_daily, synthetic_states,
)


def fixture():
    s = synthetic_states()
    # Make the station B Severe on July 3 and C absent on that issue day.
    b = s.loc[s.date.eq(pd.Timestamp("2026-07-03"))].copy()
    b["node"] = "B"
    b["state"] = "Severe"
    b["hours_lt2"] = 1.
    b["hours_lt4"] = 1.
    c = s.loc[s.date.eq(pd.Timestamp("2026-07-02"))].copy()
    c["node"] = "C"
    states = pd.concat([s, b, c], ignore_index=True)
    return dict(
        daily=synthetic_daily(), states=states,
        transitions=pd.DataFrame(), windows=simple_windows(),
        predictions=example_predictions(),
    )


class WarningViewerTests(unittest.TestCase):
    def test_defaults_are_anchored_to_selected_repo(self):
        paths=data_paths(Path("/tmp/demo"))
        self.assertEqual(paths["windows"], Path("/tmp/demo/trustworthy_outputs/transition_warning/warning_windows.csv"))
        self.assertEqual(len(paths),5)

    def test_selectable_dates_and_validation(self):
        data=fixture()
        all_dates=station_dates(data["states"], ALL_STATIONS)
        self.assertIn("2026-07-03",all_dates)
        self.assertEqual(station_dates(data["states"],"C"),["2026-07-02"])
        self.assertEqual(_issue_date("2026-07-03"),"2026-07-03")
        for bad in ("2026/07/03","2026-02-30","July 3 2026"):
            with self.assertRaises(ValueError):
                _issue_date(bad)

    def test_calendar_only_offers_valid_recorded_issue_dates(self):
        data=fixture()
        counts=available_issue_dates(
            data["states"],data["windows"],"A")
        self.assertEqual(set(counts),{
            "2026-07-02","2026-07-03","2026-07-05"})
        self.assertTrue(all(n==1 for n in counts.values()))
        self.assertEqual(
            available_issue_dates(data["states"],data["windows"],"B"),{})
        self.assertEqual(
            available_issue_dates(data["states"],data["windows"],"C"),{})
        included=available_issue_dates(data["states"],data["windows"],
                                      "B",include_severe=True)
        self.assertEqual(included,{"2026-07-03":1})
        # Known but non-issue days, including Severe/Unknown, are excluded
        # by default; the latter remain excluded even with Severe checked.
        self.assertNotIn("2026-07-07",available_issue_dates(
            data["states"],data["windows"],ALL_STATIONS,
            include_severe=True))

    def test_calendar_issue_qc_and_unknown_future_handling(self):
        data=fixture()
        w=data["windows"].copy()
        w.loc[w.issue_date.eq("2026-07-05"),"status"]="issue_qc_ineligible"
        # A future-outcome gap does NOT prevent an as-of warning
        w.loc[w.issue_date.eq("2026-07-03"),"status"]="unknown_future"
        counts=available_issue_dates(data["states"],w,"A")
        self.assertIn("2026-07-03",counts)
        self.assertNotIn("2026-07-05",counts)
        self.assertIn("2026-07-02",counts)

    def test_calendar_month_and_adjacent_date_navigation(self):
        dates=["2025-06-28","2025-07-02","2025-07-10",
               "2026-01-03"]
        months=available_months({d:1 for d in dates})
        self.assertEqual(months,[(2025,6),(2025,7),(2026,1)])
        self.assertEqual(adjacent_issue_date(dates,"2025-07-02",-1),
                         "2025-06-28")
        self.assertEqual(adjacent_issue_date(dates,"2025-07-02",1),
                         "2025-07-10")
        self.assertIsNone(adjacent_issue_date(dates,"2025-06-28",-1))
        self.assertIsNone(adjacent_issue_date(dates,"2026-01-03",1))
        self.assertIsNone(adjacent_issue_date([],"2025-07-02",1))
        with self.assertRaises(ValueError):
            adjacent_issue_date(dates,"2025-07-02",0)

    def test_one_station_selected_and_comparison(self):
        data=fixture()
        summary,models,actual=run_query(data,"A","2026-07-03")
        self.assertEqual(len(summary),1)
        self.assertEqual(len(models),9)
        self.assertEqual(len(actual),7)
        row=summary.iloc[0]
        self.assertEqual(row.current_state,"Moderate")
        self.assertAlmostEqual(row.risk_1d,0.65)
        self.assertAlmostEqual(row.risk_3d,0.65)
        self.assertAlmostEqual(row.risk_7d,0.70)
        self.assertEqual(row.model_1d,"do_history")
        self.assertEqual(row.model_7d,"markov")
        self.assertEqual(row.forecast_source_1d,"monthly_out_of_sample_hindcast")
        self.assertEqual(models.source.nunique(),1)
        self.assertEqual(models.source.iloc[0],"monthly_out_of_sample_hindcast")

    def test_all_stations_statuses_and_unknowns(self):
        data=fixture()
        summary,models,actual=run_query(data,ALL_STATIONS,"2026-07-03")
        self.assertEqual(set(summary.node),{"A","B","C"})
        self.assertEqual(summary.set_index("node").loc["B","status"],"already_severe")
        self.assertEqual(summary.set_index("node").loc["C","status"],"no_observation_on_date")
        self.assertTrue(np.isnan(summary.set_index("node").loc["B","risk_1d"]))
        self.assertEqual(len(models),9)
        self.assertEqual(len(actual),21)
        self.assertFalse(actual.loc[actual.node.eq("C"),"record_available"].any())

    def test_invalid_station_and_no_issue_date(self):
        data=fixture()
        with self.assertRaisesRegex(ValueError,"Unknown station"):
            run_query(data,"not-a-station","2026-07-03")
        s,models,actual=run_query(data,"C","2026-07-03")
        self.assertEqual(s.iloc[0].status,"no_observation_on_date")
        self.assertTrue(models.empty)
        self.assertEqual(len(actual),7)

    def test_display_and_export(self):
        self.assertEqual(display_value("risk_1d",0.341), "34.1%")
        self.assertEqual(display_value("observed_severe_within_3d",1), "Yes")
        self.assertEqual(display_value("observed_severe_within_3d",np.nan), "Unknown")
        self.assertEqual(display_value("probability",np.nan), "—")
        data=fixture()
        result=run_query(data,ALL_STATIONS,"2026-07-03")
        with tempfile.TemporaryDirectory() as folder:
            save_tables(Path(folder),*result)
            for filename in ("viewer_station_summary.csv","viewer_model_comparison.csv",
                             "viewer_observed_future.csv"):
                self.assertGreater((Path(folder)/filename).stat().st_size,10)
            self.assertEqual(len(pd.read_csv(Path(folder)/"viewer_station_summary.csv")),3)


if __name__=="__main__":
    unittest.main()
