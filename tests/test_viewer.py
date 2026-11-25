"""The app in a real browser (headless Chromium through Playwright).

Drawing is scripted with real mouse and keyboard events, aimed at a bright sphere that is found in the
rendered pixels, and checked on the mask file the backend writes. That closes the loop over display
transform, pointer mapping, label-map layout, transport and NIfTI geometry: here for a volume with
anisotropic pixels whose x axis is stored flipped. Screenshots of every step go to the folder named by
LIVERNODULECLF_SCREENSHOTS (default: the test's temporary folder).
"""
import os
import socket
import threading
import time
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import SimpleITK as sitk
from scipy import ndimage

from conftest import BLOB_CENTRE, BLOB_RADIUS
from livernoduleclf import io
from livernoduleclf.app.server import create_app

sync_api = pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")
TOKEN = "viewer-test"


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as playwright:
        try:
            chromium = playwright.chromium.launch()
        except sync_api.Error as error:
            pytest.skip(f"Chromium is not available to Playwright: {str(error).splitlines()[0]}")
        yield chromium
        chromium.close()


@pytest.fixture
def server(models_dir, tmp_path, fast_pipeline):
    import uvicorn

    app = create_app(models_dir, tmp_path / "cases", token=TOKEN, device="cpu", threads=2)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    running = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=running.run, daemon=True)
    thread.start()
    for _ in range(200):
        if running.started:
            break
        time.sleep(0.05)
    yield SimpleNamespace(origin=f"http://127.0.0.1:{port}", url=f"http://127.0.0.1:{port}/?token={TOKEN}",
                          work_dir=tmp_path / "cases", export_dir=tmp_path / "exports")
    running.should_exit = True
    thread.join(10)


@pytest.fixture
def page(browser, server, tmp_path):
    """A 1440x900 page that records script errors and refuses any request that leaves the local server."""
    context = browser.new_context(viewport={"width": 1440, "height": 900})
    page = context.new_page()
    page.problems, page.outside = [], []
    page.on("pageerror", lambda error: page.problems.append(str(error)))
    page.on("console", lambda message: message.type == "error" and page.problems.append(message.text))

    def route(request_route):
        if request_route.request.url.startswith(server.origin):
            return request_route.continue_()
        page.outside.append(request_route.request.url)
        return request_route.abort()

    page.route("**/*", route)
    shots = Path(os.environ.get("LIVERNODULECLF_SCREENSHOTS") or tmp_path / "screens")
    shots.mkdir(parents=True, exist_ok=True)
    page.shot = lambda name: page.screenshot(path=str(shots / f"{name}.png"))
    yield page
    context.close()


def bright_blob(page, canvas) -> SimpleNamespace:
    """Centre and extent, in page coordinates, of the largest bright neutral-grey area drawn on a canvas."""
    from PIL import Image

    page.mouse.move(2, 2)                               # no brush outline or crosshair over the image
    page.wait_for_timeout(120)
    box = canvas.bounding_box()
    pixels = np.asarray(Image.open(BytesIO(canvas.screenshot())).convert("RGB")).astype(int)
    grey = (pixels.min(axis=2) > 170) & (pixels.max(axis=2) - pixels.min(axis=2) < 16)
    labels, count = ndimage.label(grey)
    assert count, "no bright area on the canvas"
    rows, columns = np.nonzero(labels == np.bincount(labels.ravel())[1:].argmax() + 1)
    scale = box["width"] / pixels.shape[1]
    return SimpleNamespace(x=box["x"] + columns.mean() * scale, y=box["y"] + rows.mean() * scale,
                           width=(columns.max() - columns.min() + 1) * scale, height=(rows.max() - rows.min() + 1) * scale,
                           box=box)


def saved_mask(page, server) -> np.ndarray:
    """Press Save and return the label map the backend wrote, indexed [z, y, x]."""
    page.click("#save")
    page.wait_for_function("document.querySelector('#save-state').textContent === 'Saved'")
    folder, = [p for p in server.work_dir.iterdir() if p.is_dir()]
    return sitk.GetArrayFromImage(sitk.ReadImage(str(folder / "lesion.nii.gz")))


def open_segment_step(page, server, study) -> None:
    page.goto(server.url)
    page.wait_for_selector(".model-card")
    page.fill("#folder", str(study))
    page.shot("1-case")
    page.click("#scan")
    page.wait_for_selector(".slot")
    assert page.input_value("select[data-sequence=pre]") == "vol_003" and page.input_value("select[data-sequence=aphe]") == "vol_001"
    page.select_option("#source", "pre")
    page.select_option("select[data-sequence=aphe]", "")           # a required slot left empty blocks the next step
    assert page.is_disabled("#continue") and "Still to assign: T1W arterial phase" in page.inner_text(".bottom-bar")
    page.select_option("select[data-sequence=aphe]", "vol_001")
    assert page.is_enabled("#continue")
    page.wait_for_selector(".volume-card img")
    page.wait_for_function("[...document.images].every((image) => image.complete)")
    page.shot("2-sequences")
    page.click("#continue")
    page.wait_for_selector(".viewport.active")


def test_drawing_reaches_the_backend_in_the_right_place(page, server, study):
    volume = sitk.ReadImage(str(study / "pre.nii.gz"))
    sphere = sitk.GetArrayFromImage(volume) > 500
    i0, j0, k0 = (int(round(v)) for v in volume.TransformPhysicalPointToContinuousIndex(BLOB_CENTRE))     # 20, 14, 4
    assert volume.GetDirection()[0] == -1.0 and volume.GetSpacing() == (1.0, 2.0, 3.0)

    open_segment_step(page, server, study)
    active = page.locator(".viewport.active")
    canvas = active.locator("canvas")
    assert active.get_attribute("data-key") == "pre" and page.locator(".viewport").count() == 2
    assert "Slice 7 / 12" in active.inner_text()

    # --- slice scroll, linked by position across different grids ---
    canvas.hover()
    page.mouse.wheel(0, 100)
    page.mouse.wheel(0, 100)
    page.wait_for_function("document.querySelector('.viewport.active .vp-info').textContent.includes('Slice 5 / 12')")
    assert "Slice 9 / 20" in page.locator(".viewport[data-key=aphe]").inner_text()      # z = 12 mm on a 2 mm grid from -4

    # --- display: radiological orientation and true pixel aspect ---
    blob = bright_blob(page, canvas)
    assert blob.x > blob.box["x"] + blob.box["width"] / 2          # patient left (x = +12 mm) is on the right of the screen,
    assert blob.y < blob.box["y"] + blob.box["height"] / 2         # although the sphere sits in the low-index half of the array
    assert blob.width == pytest.approx(blob.height, rel=0.15)      # a sphere stays round with 1 x 2 mm pixels (not 2:1)
    per_mm = (blob.width + blob.height) / 2 / (2 * BLOB_RADIUS)    # screen pixels per millimetre
    other = bright_blob(page, page.locator(".viewport[data-key=aphe] canvas"))
    assert other.x - other.box["x"] == pytest.approx(blob.x - blob.box["x"], abs=3)     # same place in both viewports
    assert other.y - other.box["y"] == pytest.approx(blob.y - blob.box["y"], abs=3)

    # --- brush: 8 mm wide, dragged 6 mm across the centre of the sphere ---
    canvas.hover()
    page.keyboard.press("[")
    page.keyboard.press("[")
    assert page.input_value("#brush-size") == "8"
    page.mouse.move(blob.x - 3 * per_mm, blob.y)
    page.mouse.down()
    page.mouse.move(blob.x + 3 * per_mm, blob.y, steps=6)
    page.mouse.up()
    page.shot("3-segment-brush")
    brushed = saved_mask(page, server)
    stadium = (np.pi * 4 ** 2 + 8 * 6) / 2.0                        # mm2 over 2 mm2 per voxel
    assert set(np.nonzero(brushed)[0]) == {k0}
    assert brushed.sum() == pytest.approx(stadium, rel=0.2)
    assert not (brushed.astype(bool) & ~sphere).any()               # every marked voxel lies inside the sphere
    assert np.allclose(np.argwhere(brushed).mean(axis=0), (k0, j0, i0), atol=0.6)
    assert page.inner_text("#lesion-volume") == f"{brushed.sum() * 6 / 1000:.2f} mL" and page.inner_text("#lesion-slices") == "5 – 5"

    # --- eraser, then undo and redo ---
    page.keyboard.press("e")
    for _ in range(4):
        page.keyboard.press("[")
    page.mouse.move(blob.x, blob.y)
    page.mouse.down()
    page.mouse.up()
    erased = saved_mask(page, server)
    assert erased[k0, j0, i0] == 0 and 3 <= brushed.sum() - erased.sum() <= 10        # a 4 mm disc: about 6 voxels
    page.keyboard.press("z")
    assert np.array_equal(saved_mask(page, server), brushed)
    page.keyboard.press("Shift+Z")
    assert np.array_equal(saved_mask(page, server), erased)
    page.keyboard.press("Control+z")
    assert np.array_equal(saved_mask(page, server), brushed)

    # --- next slice, zoomed and panned; freehand outline of a 10 mm square around the centre ---
    canvas.hover()
    page.keyboard.press("ArrowDown")
    page.wait_for_function("document.querySelector('.viewport.active .vp-info').textContent.includes('Slice 4 / 12')")
    page.keyboard.down("Control")
    page.mouse.wheel(0, -300)
    page.keyboard.up("Control")
    page.mouse.down(button="middle")
    page.mouse.move(blob.box["x"] + blob.box["width"] / 2 - 80, blob.box["y"] + blob.box["height"] / 2 + 150, steps=4)
    page.mouse.up(button="middle")
    moved = bright_blob(page, canvas)
    radius_here = np.sqrt(BLOB_RADIUS ** 2 - 3.0 ** 2)              # one 3 mm slice below the centre
    zoomed = (moved.width + moved.height) / 2 / (2 * radius_here)
    assert zoomed > 1.3 * per_mm and abs(moved.x - blob.x) + abs(moved.y - blob.y) > 40
    canvas.hover()
    page.keyboard.press("f")
    half = 5 * zoomed
    page.mouse.move(moved.x - half, moved.y - half)
    page.mouse.down()
    for dx, dy in ((1, -1), (1, 1), (-1, 1)):
        page.mouse.move(moved.x + dx * half, moved.y + dy * half, steps=5)
    page.mouse.up()
    page.shot("3-segment-freehand")
    final = saved_mask(page, server)
    assert set(np.nonzero(final)[0]) == {k0 - 1, k0} and np.array_equal(final[k0], brushed[k0])
    filled = final[k0 - 1]
    assert filled.sum() == pytest.approx(10 * 10 / 2.0, rel=0.2)
    assert not (filled.astype(bool) & ~sphere[k0 - 1]).any()
    assert np.allclose(np.argwhere(filled).mean(axis=0), (j0, i0), atol=0.6)
    assert page.inner_text("#lesion-slices") == "4 – 5"

    # --- the file: native grid of the volume, and where the pipeline will see the lesion ---
    folder, = [p for p in server.work_dir.iterdir() if p.is_dir()]
    written = sitk.ReadImage(str(folder / "lesion.nii.gz"))
    assert written.GetSize() == volume.GetSize() and np.allclose(written.GetDirection(), volume.GetDirection())
    assert np.allclose(written.GetOrigin(), volume.GetOrigin()) and np.allclose(written.GetSpacing(), volume.GetSpacing())
    assert np.allclose(io.centroid(io.read_mask(folder / "lesion.nii.gz")), np.array(BLOB_CENTRE) - (0, 0, 1.5), atol=1.5)

    # --- a reload resumes the step with the saved mask ---
    page.reload()
    page.wait_for_selector(".viewport.active")
    page.wait_for_function("document.querySelector('#lesion-slices').textContent.includes('4')")
    assert page.inner_text("#lesion-volume") == f"{final.sum() * 6 / 1000:.2f} mL"
    assert page.problems == [] and page.outside == []


def test_window_level_clearing_and_freehand_erase(page, server, study):
    open_segment_step(page, server, study)
    canvas = page.locator(".viewport.active canvas")
    blob = bright_blob(page, canvas)
    window_text = page.locator(".viewport.active .vp-info span").nth(1)
    before = window_text.inner_text()
    page.mouse.move(blob.x, blob.y)
    page.mouse.down(button="right")
    page.mouse.move(blob.x + 60, blob.y + 40, steps=3)
    page.mouse.up(button="right")
    assert window_text.inner_text() != before and before.startswith("W ")
    assert page.locator(".viewport[data-key=aphe] .vp-info span").nth(1).inner_text() == before     # per-volume window

    page.keyboard.press("f")
    for half, erase in ((40, False), (15, True)):                   # fill a square, then cut a smaller one out of it
        page.click(f"button[data-erases={'true' if erase else 'false'}]")
        page.mouse.move(blob.x - half, blob.y - half)
        page.mouse.down()
        for dx, dy in ((1, -1), (1, 1), (-1, 1)):
            page.mouse.move(blob.x + dx * half, blob.y + dy * half, steps=4)
        page.mouse.up()
    ring = saved_mask(page, server)
    k, j, i = (int(round(v)) for v in np.argwhere(ring).mean(axis=0))
    assert ring.sum() > 20 and ring[k, j, i] == 0                   # the middle of the square is empty again

    page.click("button[data-edit=clear-slice]")
    assert page.inner_text("#lesion-volume") == "—" and saved_mask(page, server).sum() == 0
    page.click("button[data-edit=undo]")
    assert np.array_equal(saved_mask(page, server), ring)
    page.click("button[data-edit=clear-all]")
    assert saved_mask(page, server).sum() == 0
    page.click("button[data-edit=undo]")
    page.click("#show-overlay")                                     # hiding the overlay does not touch the mask
    assert np.array_equal(saved_mask(page, server), ring) and page.problems == []


def test_walk_through_to_the_result(page, server, study):
    open_segment_step(page, server, study)
    page.click(".viewport[data-key=aphe] .vp-pick")      # "Draw here": the arterial phase becomes the drawing sequence
    page.wait_for_selector(".viewport.active[data-key=aphe]")
    canvas = page.locator(".viewport.active canvas")
    blob = bright_blob(page, canvas)
    page.mouse.move(blob.x, blob.y)
    page.mouse.down()
    page.mouse.move(blob.x + 15, blob.y + 10, steps=3)
    page.mouse.up()
    page.click("#continue")                              # leaving the step saves the mask

    page.wait_for_selector(".qc")
    page.wait_for_selector(".viewport canvas")
    assert page.locator(".viewport").count() == 2 and page.locator(".viewport.active").count() == 0
    assert "Liver truncated by the field of view." in page.inner_text(".qc[data-sequence=pre]")
    assert "Drawn by you" in page.inner_text(".qc[data-sequence=aphe]")
    page.check("#show-liver")
    page.wait_for_timeout(400)
    page.shot("4-process-review")
    page.click("#continue")

    page.wait_for_selector("#field-age")
    page.fill("#field-age", "61")
    page.fill("#field-ast", "480000")
    assert "Outside the usual range" in page.inner_text("[data-field=ast]")
    page.fill("#field-ast", "48")
    page.fill("#field-alt", "36")
    page.wait_for_function("document.querySelector('[data-score-card=fib4] .preview').textContent.includes('still needs Platelet count')")
    page.fill("#field-platelets", "140")
    page.wait_for_function("document.querySelector('[data-score=fib4]').textContent === '3.49'")      # 61 x 48 / (140 x 6)
    page.click("#field-lirads button[data-choice='LR-4']")
    page.shot("5-inputs")
    page.click("#predict")

    page.wait_for_selector("#probability")
    page.wait_for_function("[...document.images].every((image) => image.complete && image.naturalWidth > 0)")
    assert page.inner_text("#probability").endswith("%") and "risk group" in page.inner_text("#risk-group")
    assert "Research use only" in page.inner_text(".research-notice")
    assert "Liver disease etiology" in page.inner_text("#not-provided")
    assert "provisional model" in page.inner_text(".headline").lower()
    page.click("#save-results")
    page.fill("#destination", str(server.export_dir))
    page.click("#export")
    page.wait_for_function("document.querySelector('#saved').textContent.startsWith('Saved to')")
    exported, = server.export_dir.iterdir()
    assert page.inner_text("#saved") == f"Saved to {exported}" and (exported / "report.pdf").is_file()
    assert (exported / "masks" / "aphe_lesion.nii.gz").is_file() and (exported / "lesion.nii.gz").is_file()
    page.shot("6-result")

    page.click("#new-case")
    page.wait_for_selector(".model-card")
    assert page.locator("#steps .step.current").inner_text().endswith("Case")
    assert len([p for p in server.work_dir.iterdir() if p.is_dir()]) == 1          # the finished case stays on disk
    assert page.problems == [] and page.outside == []


def test_model_without_images_goes_straight_to_the_inputs(page, server):
    page.goto(server.url)
    page.locator(".model-card", has_text="No images needed").click()
    page.click("#continue")
    page.wait_for_selector("#field-age")
    assert page.locator("#steps .step.skipped").count() == 3
    assert "Either is enough" in page.inner_text("[data-score-card=meld]")
    page.fill("#field-meld", "14")
    page.wait_for_function("document.querySelector('[data-score-card=meld] .preview').textContent.includes('typed score takes precedence')")
    page.shot("5-inputs-no-images")
    page.click("#predict")
    page.wait_for_selector("#probability")
    assert page.locator("#not-provided li").count() == 3 and page.problems == [] and page.outside == []
