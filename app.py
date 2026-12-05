"""SnapReady demo in the browser: live webcam coaching, or check an uploaded photo.

    python app.py      # open the printed link and allow the camera
"""

import base64
import json
import logging
import tempfile
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

from check import FACE_OVAL, Checker
from finish import Finisher
from guide import RULE_ORDER, Coach, evaluate

HFOV = 70   # assumed horizontal field of view of a laptop webcam, degrees
RULES = json.loads(Path(__file__).with_name("config.json").read_text())["rules"]
LIVE_RULES = {
    **RULES,
    "head_turn": {"max_abs": 8.0},
    "gaze_x": {"max_abs": 0.10},
}
UPLOAD_CROP_CHECKS = {"offset_x", "offset_y"}
GREEN, ORANGE = (60, 200, 60), (0, 140, 255)

checker = Checker()
finisher = Finisher()


def measure(rgb, mirrored, known_camera=True):
    """Browser RGB image -> (BGR image the right way round, measurements)."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if mirrored:
        bgr = cv2.flip(bgr, 1)
    analysis_scale = min(1.0, 1600 / max(bgr.shape[:2]))
    analysis = cv2.resize(bgr, None, fx=analysis_scale, fy=analysis_scale,
                          interpolation=cv2.INTER_AREA) if analysis_scale < 1 else bgr
    focal_px = analysis.shape[1] / 2 / np.tan(np.radians(HFOV / 2)) if known_camera else None
    measurements = checker(analysis, focal_px)
    if measurements is not None:
        measurements["points"] /= analysis_scale
    return bgr, measurements


def draw(bgr, measurements, banner, progress, mirrored):
    """Face outline, instruction banner and hold-still progress bar, as RGB."""
    view = bgr.copy()
    if measurements is not None:
        outline = measurements["points"][FACE_OVAL].astype(np.int32)
        cv2.polylines(view, [outline], True, GREEN if progress else ORANGE, 2, cv2.LINE_AA)
    if mirrored:
        view = cv2.flip(view, 1)
    width = view.shape[1]
    cv2.rectangle(view, (0, 0), (width, 44), (40, 40, 40), -1)
    cv2.rectangle(view, (0, 38), (int(width * progress), 44), GREEN, -1)
    cv2.putText(view, banner, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return cv2.cvtColor(view, cv2.COLOR_BGR2RGB)


def checklist(measurements=None, checks=(), *, status, known_camera=True, crop_fits=None):
    """Markdown table: every rule with its current value and allowed range."""
    results = {name: passed for name, passed, _ in checks}
    rules = LIVE_RULES if known_camera else RULES
    rows = ["### Photo requirements", "", status, "",
            "| Status | Check | Value | Allowed |", "|---|---|---|---|"]
    for name in RULE_ORDER:
        if name not in rules:
            continue
        limits = ", ".join(f"{kind} {limit:.3g}" for kind, limit in rules[name].items())
        value = measurements.get(name) if measurements is not None else None
        if name == "distance_cm" and not known_camera:
            state, display = "Live only", "—"
        elif name in UPLOAD_CROP_CHECKS and not known_camera:
            if crop_fits is True:
                state = "✅ Framed by crop"
            elif crop_fits is False:
                state = "Needs more room"
            else:
                state = "Checked when cropped"
            display, limits = "—", "Square crop"
        elif name not in results or value is None:
            state, display = "Waiting", "—"
        else:
            state = "✅ Pass" if results[name] else "❌ Fail"
            display = f"{value:.3g}" if np.isfinite(value) else "—"
        rows.append(f"| {state} | {name} | {display} | {limits} |")
    return "\n".join(rows)


def coach_preview(rgb):
    """Display the live overlay without saving an image to disk for every frame."""
    if rgb.shape[1] > 900:
        scale = 900 / rgb.shape[1]
        rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        return "<p>Coach preview unavailable.</p>"
    data = base64.b64encode(encoded).decode("ascii")
    return f'<img src="data:image/jpeg;base64,{data}" alt="Coach preview" style="width:100%; display:block">'


def write_photo_file(bgr, prefix, suffix, options=()):
    """Create a download and remove incomplete files if saving fails."""
    with tempfile.NamedTemporaryFile(prefix=prefix, suffix=suffix, delete=False) as file:
        path = Path(file.name)
    try:
        if not cv2.imwrite(str(path), bgr, options):
            raise OSError(f"Could not write {path.name}")
    except (OSError, cv2.error):
        path.unlink(missing_ok=True)
        raise
    return str(path)


def download_photo(rgb):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return write_photo_file(bgr, "snapready-", ".jpg", (cv2.IMWRITE_JPEG_QUALITY, 95))


def download_original(bgr):
    return write_photo_file(bgr, "snapready-original-", ".png")


def live(rgb, coach, photo):
    """One webcam frame: coach the user, and take the photo once every rule holds."""
    if photo is not None:
        # Keep the checklist and guide tied to the saved frame until Retake.
        return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), coach
    if rgb is None:
        coach.reset()
        return (None, checklist(status="Start the camera to check your photo."),
                gr.skip(), gr.skip(), gr.skip(), coach)
    bgr, measurements = measure(rgb, mirrored=True)
    checks, todo, capture = coach.update(bgr, measurements)
    photo = gr.skip()
    download = gr.skip()
    original_download = gr.skip()
    if capture is not None:
        frame, frame_measurements = capture
        edited_path = None
        try:
            edited = cv2.cvtColor(finisher(frame, frame_measurements["points"]), cv2.COLOR_BGR2RGB)
            edited_path = download_photo(edited)
            original_path = download_original(frame)
        except ValueError as error:
            coach.reset()
            todo = str(error)
        except (OSError, cv2.error):
            if edited_path is not None:
                Path(edited_path).unlink(missing_ok=True)
            logging.getLogger(__name__).exception("Live photo could not be saved")
            coach.reset()
            todo = "Could not save the photo. Check your Mac's free disk space."
            gr.Warning(todo)
        else:
            photo = edited
            download = gr.update(value=edited_path, interactive=True)
            original_download = gr.update(value=original_path, interactive=True)
            bgr, measurements = frame, frame_measurements
            checks = evaluate(measurements, coach.rules)
    if isinstance(photo, np.ndarray):
        banner, progress = "Captured! Press Retake for another", 1.0
    elif todo is not None:
        banner, progress = todo, 0.0
    else:
        progress = coach.progress
        banner = f"Hold still... {int(progress * 100)}%"
    view = coach_preview(draw(bgr, measurements, banner, progress, mirrored=True))
    return view, checklist(measurements, checks, status=banner), photo, download, original_download, coach


def single(rgb):
    """Check an uploaded photo and center it in a square crop."""
    if rgb is None:
        return (None, checklist(status="Upload a photo to check it.", known_camera=False),
                None, gr.update(value=None, interactive=False))
    bgr, measurements = measure(rgb, mirrored=False, known_camera=False)
    checks = [check for check in evaluate(measurements, RULES) if check[0] not in UPLOAD_CROP_CHECKS]
    failing = [text for _, passed, text in checks if not passed]
    crop_fits = None
    photo = None
    download = gr.update(value=None, interactive=False)
    if not failing:
        try:
            photo = cv2.cvtColor(finisher(bgr, measurements["points"], fit_upload=True), cv2.COLOR_BGR2RGB)
            download = gr.update(value=download_photo(photo), interactive=True)
            crop_fits = True
        except ValueError as error:
            crop_fits = False
            failing.insert(0, str(error))
            gr.Warning(str(error))
    banner = failing[0] if failing else "All upload checks pass"
    view = draw(bgr, measurements, banner, 0.0 if failing else 1.0, mirrored=False)
    return (view, checklist(measurements, checks, status=banner, known_camera=False, crop_fits=crop_fits),
            photo, download)


with gr.Blocks(title="SnapReady") as demo:
    gr.Markdown("# SnapReady\nA webcam coach for 600 x 600 photo previews. "
                "For a U.S. passport, take the original photo against a plain white background "
                "and submit the unedited camera file.")
    with gr.Tab("Live"):
        coach = gr.State(Coach(LIVE_RULES))
        with gr.Row():
            webcam = gr.Image(sources="webcam", streaming=True, label="Camera",
                              webcam_options=gr.WebcamOptions(constraints={
                                  "width": {"ideal": 1920}, "height": {"ideal": 1080}}))
            view = gr.HTML(label="Coach", show_label=True, container=True, scale=1)
        with gr.Row():
            table = gr.Markdown(checklist(status="Start the camera to check your photo."))
            with gr.Column():
                photo = gr.Image(label="Edited preview (600 x 600)", format="jpeg", interactive=False)
                photo_download = gr.DownloadButton("Download edited preview", interactive=False)
                original_download = gr.DownloadButton("Download unedited camera frame", interactive=False)
                retake = gr.Button("Retake")
        webcam.stream(live, [webcam, coach, photo],
                      [view, table, photo, photo_download, original_download, coach],
                      stream_every=0.1, show_progress="hidden")
        retake.click(lambda: (Coach(LIVE_RULES), None, None, checklist(status="Ready for a new photo."),
                              gr.update(value=None, interactive=False), gr.update(value=None, interactive=False)),
                     None, [coach, photo, view, table, photo_download, original_download])
    with gr.Tab("Photo"):
        with gr.Row():
            upload = gr.Image(sources="upload", label="Your photo")
            upload_view = gr.Image(label="Checks")
        with gr.Row():
            upload_table = gr.Markdown(checklist(status="Upload a photo to check it.", known_camera=False))
            upload_photo = gr.Image(label="Edited preview (600 x 600)", format="jpeg")
            upload_download = gr.DownloadButton("Download edited preview", interactive=False)
        upload.change(single, upload, [upload_view, upload_table, upload_photo, upload_download])

if __name__ == "__main__":
    demo.launch()
