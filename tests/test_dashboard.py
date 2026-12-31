"""Dashboard smoke tests using the committed data outputs."""
from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


class DashboardTests(unittest.TestCase):
    def test_dashboard_and_dispatch_selection(self):
        app = AppTest.from_file(str(APP), default_timeout=45).run()
        self.assertFalse(app.exception)
        self.assertEqual(
            [tab.label for tab in app.tabs],
            ["Electricity Demand", "Forecast Performance", "Demand Response"],
        )
        metrics = {metric.label: metric.value for metric in app.metric}
        self.assertEqual(metrics["Hourly records"], "8,760")
        self.assertEqual(metrics["Observed peak demand"], "160.56 GW")
        app.selectbox[1].select("Published Forecast").run()
        self.assertFalse(app.exception)
        metrics = {metric.label: metric.value for metric in app.metric}
        self.assertEqual(metrics["Recall"], "83.33%")
        self.assertEqual(metrics["False alarms"], "11")

        app.selectbox[1].select("Random Forest").run()
        self.assertFalse(app.exception)
        metrics = {metric.label: metric.value for metric in app.metric}
        self.assertEqual(metrics["Recall"], "0.00%")
        self.assertEqual(metrics["False alarms"], "31")


if __name__ == "__main__":
    unittest.main()
