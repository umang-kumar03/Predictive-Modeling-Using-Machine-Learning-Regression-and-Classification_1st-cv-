"""Streamlit smoke tests: every page must render without raising an exception.
Uses streamlit.testing.v1.AppTest (headless).  Run: pytest -q tests/test_app_smoke.py"""
import glob
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP = os.path.join(ROOT, "streamlit_app")
HAVE_ASSETS = os.path.exists(os.path.join(APP, "assets", "mnist_test.npz"))

pytestmark = pytest.mark.skipif(not HAVE_ASSETS, reason="run scripts/build_app_assets.py first")


def _run(path):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(path, default_timeout=180)
    at.run()
    return at


def test_home_page():
    at = _run(os.path.join(APP, "Home.py"))
    assert not at.exception
    assert any("Predictive Modeling" in t.value for t in at.title)


@pytest.mark.parametrize("page", sorted(glob.glob(os.path.join(APP, "pages", "*.py"))),
                         ids=lambda p: os.path.basename(p))
def test_every_page_renders(page):
    at = _run(page)
    assert not at.exception, at.exception


def test_digit_page_predicts_test_image():
    at = _run(os.path.join(APP, "pages", "1_Handwritten_Digit_Recognition.py"))
    at.radio[0].set_value("MNIST test image").run()
    assert not at.exception
    assert any("Prediction:" in s.value for s in at.subheader)


def test_superconductivity_page_predicts():
    at = _run(os.path.join(APP, "pages", "3_Superconductivity_Prediction.py"))
    assert not at.exception
    assert len(at.dataframe) >= 1


def test_superconductivity_manual_prediction():
    at = _run(os.path.join(APP, "pages", "3_Superconductivity_Prediction.py"))
    at.button[0].click().run()
    assert not at.exception
    assert any("Spread between models" in caption.value for caption in at.caption)


def test_fashion_random_image_button_renders_on_first_visit():
    at = _run(os.path.join(APP, "pages", "2_Fashion_Image_Classification.py"))
    assert not at.exception
    assert any("Random image" in button.label for button in at.button)
