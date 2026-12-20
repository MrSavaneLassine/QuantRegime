"""Chaque page du dashboard doit s'afficher sans erreur avec les fichiers fournis."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app"
PAGES = [APP / "app.py", *sorted((APP / "pages").glob("*.py"))]


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_page_runs(page):
    at = AppTest.from_file(str(page), default_timeout=60).run()
    assert not at.exception and not at.error


@pytest.mark.parametrize("page", PAGES[2:], ids=lambda p: p.stem)
def test_every_sidebar_option_runs(page):
    at = AppTest.from_file(str(page), default_timeout=60).run()
    for i in range(len(at.sidebar.radio)):
        for option in at.sidebar.radio[i].options:
            at.sidebar.radio[i].set_value(option)
            assert not at.run().exception, f"{page.stem} : {option}"
