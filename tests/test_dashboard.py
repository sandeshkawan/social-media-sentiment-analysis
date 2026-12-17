"""Smoke test: render the dashboard headlessly for each dataset and fail on any exception.

Run from the project folder (after run_pipeline.py):
    .venv\\Scripts\\python tests\\test_dashboard.py
"""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app" / "dashboard.py")


def check(dataset_index: int) -> None:
    at = AppTest.from_file(APP, default_timeout=120).run()
    if dataset_index:
        at.sidebar.selectbox[0].select_index(dataset_index).run()
    assert not at.exception, at.exception
    name = at.sidebar.selectbox[0].value
    metrics = {m.label: m.value for m in at.metric}
    print(f"OK  dataset={name}  metrics={metrics}  warnings={[w.value[:40] for w in at.warning]}")

    # Narrow the filters to a single sentiment and check the app still renders.
    at.sidebar.multiselect[2].set_value(["negative"]).run()
    assert not at.exception, at.exception
    print(f"OK  negative-only filter: posts={at.metric[0].value}")


if __name__ == "__main__":
    at = AppTest.from_file(APP, default_timeout=120).run()
    n = len(at.sidebar.selectbox[0].options) if at.sidebar.selectbox else 0
    for i in range(n):
        check(i)
    print("Dashboard smoke test passed for", n, "dataset(s).")
