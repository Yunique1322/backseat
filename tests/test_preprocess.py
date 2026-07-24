"""Preprocessing tests: dark-terminal detection and inversion."""

from PIL import Image

from backseat.capture.preprocess import mean_luminance, normalize_for_ocr


def _solid(color) -> Image.Image:
    return Image.new("RGB", (32, 16), color)


def test_mean_luminance_black_and_white():
    assert mean_luminance(_solid((0, 0, 0))) < 1.0
    assert mean_luminance(_solid((255, 255, 255))) > 254.0


def test_dark_image_is_inverted():
    dark = _solid((10, 10, 10))
    out, inverted = normalize_for_ocr(dark, invert_dark=True, threshold=128)
    assert inverted is True
    # After inversion a near-black image becomes near-white.
    assert mean_luminance(out) > 200.0


def test_light_image_is_not_inverted():
    light = _solid((240, 240, 240))
    out, inverted = normalize_for_ocr(light, invert_dark=True, threshold=128)
    assert inverted is False
    assert mean_luminance(out) > 200.0


def test_inversion_can_be_disabled():
    dark = _solid((10, 10, 10))
    out, inverted = normalize_for_ocr(dark, invert_dark=False, threshold=128)
    assert inverted is False
    assert mean_luminance(out) < 50.0
