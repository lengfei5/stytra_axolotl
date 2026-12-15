from pathlib import Path
from queue import Queue
from types import SimpleNamespace

import cv2
import numpy as np
import pyqtgraph as pg
import pytest
from PyQt5.QtCore import QPointF, QRectF, QTimer
from PyQt5.QtGui import QColor, QImage, QPainter, QPainterPath, QTransform
from PyQt5.QtWidgets import QApplication
from lightparam import Param, Parametrized

from stytra.calibration import CalibrationException, CircleCalibrator
from stytra.examples.closed_loop_snapping_axolotl import (
    HeadRelativeDotStimulus,
    WigglingRedDotProtocol,
)
from stytra.gui.camera_display import CameraViewCalib, CameraViewWidget

pg.setConfigOptions(imageAxisOrder="row-major")

SNAPSHOT = (
    Path(__file__).parents[4]
    / "results"
    / "stytra_test"
    / "empty_protocol"
    / "261203_f0"
    / "114555_20261203_115804_img.png"
)


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


class _FakeDispatcher:
    def __init__(self):
        self.gui_queue = Queue()


class _FakeCamera:
    def __init__(self):
        self.control_queue = None
        self.rotation = 0


class _FakeExperiment:
    def __init__(self, calibrator, sample=None):
        self.camera = _FakeCamera()
        self.camera_state = Parametrized(
            "camera/state", params=dict(paused=Param(False))
        )
        self.gui_timer = QTimer()
        self.frame_dispatcher = _FakeDispatcher()
        self.calibrator = calibrator
        self.acc_tracking = SimpleNamespace(
            stored_data=[] if sample is None else [sample]
        )


def _make_view(app, calibrator, frame=None, view_cls=CameraViewCalib):
    experiment = _FakeExperiment(calibrator)
    view = view_cls(experiment=experiment)
    view.show()
    if frame is not None:
        view.frame_queue.put((0.0, frame))
        view.retrieve_image()
    app.processEvents()
    return view


def test_arena_roi_available_in_plain_camera_panel(app):
    calibrator = CircleCalibrator()
    frame = np.zeros((1536, 2048), dtype=np.uint8)
    view = _make_view(app, calibrator, frame, view_cls=CameraViewWidget)

    assert isinstance(view, CameraViewWidget)
    assert not view.roi_arena.isVisible()

    view.btn_arena.setChecked(True)
    app.processEvents()

    assert view.roi_arena.isVisible()
    cx, cy, r = calibrator.arena()
    assert r == pytest.approx(0.4 * 1536)
    assert (cx, cy) == pytest.approx((1024.0, 768.0))

    view.close()


def test_arena_roi_restored_and_edited_offscreen(app):
    calibrator = CircleCalibrator()
    calibrator.arena_center = (1000.0, 700.0)
    calibrator.arena_radius = 300.0

    frame = np.zeros((1536, 2048), dtype=np.uint8)
    view = _make_view(app, calibrator, frame)

    assert view.current_image.shape == (1536, 2048)
    assert view.image_item.boundingRect() == QRectF(0, 0, 2048, 1536)
    x_range, y_range = view.display_area.viewRange()
    assert x_range[0] <= 700.0 <= x_range[1]
    assert y_range[0] <= 500.0 <= y_range[1]
    assert view.btn_arena.isChecked()
    assert view.roi_arena.isVisible()
    assert view.roi_arena.pos() == QPointF(700.0, 400.0)
    assert view.roi_arena.size() == QPointF(600.0, 600.0)

    view.roi_arena.setPos((500.0, 300.0), finish=False)
    view.roi_arena.setSize((400.0, 400.0))
    app.processEvents()

    assert calibrator.arena() == (700.0, 500.0, 200.0)
    cx, cy, r = calibrator.arena()
    assert frame[int(round(cy)), int(round(cx))] == 0
    assert int(round(cy)) < frame.shape[0]
    assert int(round(cx)) < frame.shape[1]

    view.btn_arena.setChecked(False)
    app.processEvents()
    assert not view.roi_arena.isVisible()
    assert calibrator.arena() == (700.0, 500.0, 200.0)

    view.close()


def test_arena_roi_default_on_toggle(app):
    calibrator = CircleCalibrator()
    assert calibrator.arena() is None

    frame = np.zeros((1536, 2048), dtype=np.uint8)
    view = _make_view(app, calibrator, frame)
    assert not view.btn_arena.isChecked()
    assert not view.roi_arena.isVisible()

    view.btn_arena.setChecked(True)
    app.processEvents()

    assert view.roi_arena.isVisible()
    cx, cy, r = calibrator.arena()
    assert r == pytest.approx(0.4 * 1536)
    assert (cx, cy) == pytest.approx((1024.0, 768.0))

    view.close()


def test_find_triangle_inside_arena_snapshot(app):
    if not SNAPSHOT.is_file():
        pytest.skip("calibration snapshot not available")

    image = cv2.imread(str(SNAPSHOT), cv2.IMREAD_UNCHANGED)
    assert image.shape == (1536, 2048)

    calibrator = CircleCalibrator()
    canvas = QImage(640, 480, QImage.Format_RGB32)
    painter = QPainter(canvas)
    calibrator.paint_calibration_pattern(painter, 480, 640)
    painter.end()
    assert calibrator.points.shape == (3, 2)

    calibrator.arena_center = (975.0, 868.0)
    calibrator.arena_radius = 550.0
    calibrator.find_transform_matrix(image)

    expected = np.array([[907.0, 528.0], [1060.0, 527.0], [910.0, 781.0]])
    found = calibrator.points_cam
    assert found.shape == (3, 2)
    for point in expected:
        assert np.min(np.hypot(*(found - point).T)) < 5.0

    cx, cy, r = calibrator.arena()
    assert np.all(np.hypot(found[:, 0] - cx, found[:, 1] - cy) < r)

    cam_to_proj = np.array(calibrator.cam_to_proj)
    proj_to_cam = np.array(calibrator.proj_to_cam)
    assert cam_to_proj.shape == (2, 3)
    assert proj_to_cam.shape == (2, 3)
    mapped = np.hstack([calibrator.points, np.ones((3, 1))]) @ proj_to_cam.T
    assert np.allclose(mapped, found, atol=1e-6)


def test_find_triangle_without_arena_unchanged(app):
    if not SNAPSHOT.is_file():
        pytest.skip("calibration snapshot not available")

    image = cv2.imread(str(SNAPSHOT), cv2.IMREAD_UNCHANGED)
    calibrator = CircleCalibrator()
    canvas = QImage(640, 480, QImage.Format_RGB32)
    painter = QPainter(canvas)
    calibrator.paint_calibration_pattern(painter, 480, 640)
    painter.end()

    assert calibrator.arena() is None
    with pytest.raises(CalibrationException):
        calibrator.find_transform_matrix(image)


_ARENA_SHAPE = (400, 500)
_ARENA_CENTERS = ((180.0, 260.0), (300.0, 260.0), (180.0, 140.0))
_ARENA = (240.0, 200.0, 120.0)


def _synthetic_arena_image(extra_dot=None):
    image = np.full(_ARENA_SHAPE, 40, dtype=np.uint8)
    yy, xx = np.mgrid[0 : _ARENA_SHAPE[0], 0 : _ARENA_SHAPE[1]]
    for cx, cy in _ARENA_CENTERS:
        image[(xx - cx) ** 2 + (yy - cy) ** 2 <= 9.0**2] = 255
    if extra_dot is not None:
        cx, cy, radius, value = extra_dot
        image[(xx - cx) ** 2 + (yy - cy) ** 2 <= radius**2] = value
    return image


def test_find_triangle_ignores_outside_intensity(app):
    reference = CircleCalibrator._find_triangle(_synthetic_arena_image(), arena=_ARENA)
    for extra_dot in (
        (430.0, 60.0, 25.0, 255),
        (430.0, 60.0, 25.0, 0),
        (20.0, 380.0, 40.0, 255),
    ):
        found = CircleCalibrator._find_triangle(
            _synthetic_arena_image(extra_dot), arena=_ARENA
        )
        assert np.allclose(found, reference)


def test_find_triangle_excludes_outside_dots(app):
    image = _synthetic_arena_image((430.0, 60.0, 25.0, 255))
    found = CircleCalibrator._find_triangle(image, arena=_ARENA)
    assert found.shape == (3, 2)
    for point in _ARENA_CENTERS:
        assert np.min(np.hypot(*(found - point).T)) < 2.0


def test_find_triangle_arena_outside_image_raises(app):
    image = _synthetic_arena_image()
    with pytest.raises(CalibrationException):
        CircleCalibrator._find_triangle(image, arena=(2000.0, 2000.0, 50.0))


def test_find_triangle_ignores_dot_straddling_arena_edge(app):
    cx, cy, r = _ARENA
    image = _synthetic_arena_image((cx + r + 4.0, cy, 9.0, 255))
    found = CircleCalibrator._find_triangle(image, arena=_ARENA)
    assert np.all(np.hypot(found[:, 0] - cx, found[:, 1] - cy) < r)
    for point in _ARENA_CENTERS:
        assert np.min(np.hypot(*(found - point).T)) < 2.0


def test_calibration_requires_arena(app):
    calibrator = CircleCalibrator()
    calibrator.points = np.array([[0.0, 0.0], [80.0, 0.0], [0.0, 46.0]])
    assert calibrator.arena() is None
    with pytest.raises(CalibrationException, match="Arena ROI"):
        calibrator.find_transform_matrix(_synthetic_arena_image())


def test_detected_dots_shown_in_camera_panel(app):
    calibrator = CircleCalibrator()
    calibrator.points = np.array([[0.0, 0.0], [80.0, 0.0], [0.0, 46.0]])
    calibrator.arena_center = _ARENA[:2]
    calibrator.arena_radius = _ARENA[2]
    image = _synthetic_arena_image((430.0, 60.0, 25.0, 255))
    calibrator.find_transform_matrix(image)

    view = _make_view(app, calibrator, image)
    view.show_calibration(calibrator)
    xs, ys = view.points_calib.getData()
    shown = np.column_stack([xs, ys])
    assert shown.shape == (3, 2)
    assert np.allclose(np.sort(shown, 0), np.sort(calibrator.points_cam, 0))
    cx, cy, r = calibrator.arena()
    assert np.all(np.hypot(shown[:, 0] - cx, shown[:, 1] - cy) < r)
    view.close()


def _render_dot(calibrator, dot_radius=40.0, width=640, height=480, clip_mask=None):
    sample = SimpleNamespace(f0_x=300.0, f0_y=200.0, f0_theta=0.0)
    experiment = _FakeExperiment(calibrator, sample=sample)
    stimulus = HeadRelativeDotStimulus(
        duration=1.0,
        forward_offset=0.0,
        lateral_amplitude=0.0,
        lateral_frequency=0.0,
        dot_radius=dot_radius,
        clip_mask=clip_mask,
    )
    stimulus._experiment = experiment
    stimulus._elapsed = 0.0
    stimulus.update()

    canvas = QImage(width, height, QImage.Format_RGB32)
    canvas.fill(QColor(255, 255, 255))
    painter = QPainter(canvas)
    stimulus.paint(painter, width, height)
    painter.end()

    bits = canvas.constBits()
    bits.setsize(canvas.sizeInBytes())
    buffer = np.frombuffer(bits, dtype=np.uint8).reshape(
        height, canvas.bytesPerLine() // 4, 4
    )
    return buffer[:, :, 2], buffer[:, :, 1], buffer[:, :, 0]


def test_dot_log_positions_and_distances(tmp_path):
    import pandas as pd

    calibrator = CircleCalibrator()
    calibrator.mm_px = 0.2
    calibrator.cam_to_proj = ((-1.0, 0.0, 1000.0), (0.0, 1.0, 50.0))
    calibrator.proj_to_cam = ((-1.0, 0.0, 1000.0), (0.0, 1.0, -50.0))
    sample = SimpleNamespace(
        f0_x=300.0, f0_y=200.0, f0_theta=np.pi, body_x=250.0, body_y=200.0
    )
    experiment = _FakeExperiment(calibrator, sample=sample)
    experiment.protocol_runner = SimpleNamespace(t=31.5)
    stimulus = HeadRelativeDotStimulus(
        duration=60.0, forward_offset=5.0, lateral_amplitude=0.0
    )
    stimulus._experiment = experiment
    stimulus.start()
    stimulus.update()
    experiment.acc_tracking.stored_data = []
    stimulus.update()

    rows = stimulus.saved_log.rows
    assert len(rows) == 2
    t, dot_x, dot_y, dot_xp, dot_yp, d_nose, d_body = rows[0]
    assert t == 31.5
    assert np.allclose([dot_x, dot_y], [325.0, 200.0])
    assert np.allclose([dot_xp, dot_yp], [675.0, 250.0])
    assert np.isclose(d_nose, 5.0) and np.isclose(d_body, 15.0)
    assert np.isnan(rows[1][1:]).all()

    name = stimulus.saved_log.save(tmp_path / "123456_dot_log", "hdf5")
    assert name == "123456_dot_log.hdf5"
    df = pd.read_hdf(tmp_path / name)
    assert list(df.columns) == [
        "t", "dot_x", "dot_y", "dot_x_proj", "dot_y_proj", "dist_nose_mm", "dist_body_mm"
    ]
    assert len(df) == 2

    stimulus.start()
    assert stimulus.saved_log.is_empty()


def test_axolotl_output_has_body_centre():
    from stytra.experiments.fish_pipelines import AxolotlTrackingPipeline

    frame = np.full((400, 400), 200, np.uint8)
    cv2.ellipse(frame, (200, 200), (60, 10), 0, 0, 360, 60, -1)
    cv2.circle(frame, (255, 200), 16, 60, -1)
    pipeline = AxolotlTrackingPipeline()
    pipeline.setup()
    pipeline.fishtrack._params.fish_area = (300, 20000)
    _, output = pipeline.run(frame)
    assert abs(output.body_x - 205) < 10 and abs(output.body_y - 200) < 2
    assert abs(output.f0_x - 270) < 10


@pytest.mark.parametrize(
    "fallback, recovered",
    [("off", False), ("absolute", True), ("quantile", True)],
)
def test_still_axolotl_missed_at_start_is_redetected(fallback, recovered):
    from stytra.experiments.fish_pipelines import AxolotlTrackingPipeline

    frame = np.full((400, 400), 90, np.uint8)
    cv2.ellipse(frame, (200, 200), (60, 10), 0, 0, 360, 10, -1)
    cv2.circle(frame, (255, 200), 16, 10, -1)
    frame = cv2.GaussianBlur(frame, (9, 9), 0)
    pipeline = AxolotlTrackingPipeline()
    pipeline.setup()
    params = pipeline.fishtrack._params
    params.arena_x, params.arena_y, params.arena_r = 200.0, 200.0, 190.0
    params.fallback, params.bg_threshold, params.fallback_bg_threshold = fallback, 25, 30
    params.fix_background = False
    params.fish_area = (300, 400)
    for _ in range(120):
        pipeline.run(frame)
    params.fish_area = (300, 20000)
    outputs = [pipeline.run(frame)[1] for _ in range(60)]
    detected = [not np.isnan(o.f0_x) for o in outputs]
    assert all(detected) if recovered else not any(detected)
    if recovered:
        assert abs(outputs[-1].f0_x - 270) < 10 and abs(outputs[-1].f0_y - 200) < 3
        assert pipeline.fishtrack.background.median_small[44, 44] > 80


def test_dot_clipped_to_arena_affine(app):
    calibrator = CircleCalibrator()
    calibrator.mm_px = 0.2
    calibrator.cam_to_proj = ((0.9, 0.35, 60.0), (-0.25, 1.15, 30.0))
    calibrator.arena_center = (300.0, 200.0)
    calibrator.arena_radius = 120.0

    red, green, blue = _render_dot(calibrator)
    is_red = (red > 200) & (green < 60) & (blue < 60)
    assert is_red.sum() > 0

    projmat = np.array(calibrator.cam_to_proj)
    transform = QTransform(
        projmat[0, 0],
        projmat[1, 0],
        projmat[0, 1],
        projmat[1, 1],
        projmat[0, 2],
        projmat[1, 2],
    )
    arena_path = QPainterPath()
    arena_path.addEllipse(QPointF(300.0, 200.0), 120.0, 120.0)
    arena_path = transform.map(arena_path)

    ys, xs = np.nonzero(is_red)
    outside = [
        (x, y)
        for x, y in zip(xs, ys)
        if not arena_path.contains(QPointF(x + 0.5, y + 0.5))
    ]
    assert outside == []

    dot_area = np.pi * (40.0 / 0.2) ** 2
    arena_area = np.pi * 120.0**2 * abs(np.linalg.det(projmat[:, :2]))
    assert is_red.sum() < dot_area
    assert is_red.sum() == pytest.approx(arena_area, rel=0.02)


def test_dot_clip_preserves_existing_clip(app):
    calibrator = CircleCalibrator()
    calibrator.mm_px = 0.2
    calibrator.cam_to_proj = ((0.9, 0.35, 60.0), (-0.25, 1.15, 30.0))
    calibrator.arena_center = (300.0, 200.0)
    calibrator.arena_radius = 120.0

    red, green, blue = _render_dot(
        calibrator, clip_mask=[(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)]
    )
    is_red = (red > 200) & (green < 60) & (blue < 60)
    assert is_red.sum() > 0
    assert not np.any(is_red[:, 320:])


def test_dot_suppressed_without_arena(app):
    calibrator = CircleCalibrator()
    calibrator.mm_px = 0.2
    calibrator.cam_to_proj = ((0.9, 0.35, 60.0), (-0.25, 1.15, 30.0))

    red, green, blue = _render_dot(calibrator)
    assert not np.any((red > 200) & (green < 60) & (blue < 60))
    assert np.all(red == 255)
    assert np.all(green == 255)
    assert np.all(blue == 255)


def test_arena_roi_persisted_through_parameter_tree(app):
    from lightparam import ParameterTree

    from stytra.utilities import prepare_json

    calibrator = CircleCalibrator()
    calibrator.arena_center = (975.0, 868.0)
    calibrator.arena_radius = 550.0
    tree = ParameterTree()
    tree.add(calibrator)
    saved = prepare_json(tree.serialize())

    restored = CircleCalibrator()
    restored_tree = ParameterTree()
    restored_tree.add(restored)
    restored_tree.deserialize(saved)
    assert restored.arena() == (975.0, 868.0, 550.0)

    empty = CircleCalibrator()
    empty_tree = ParameterTree()
    empty_tree.add(empty)
    empty_tree.deserialize(prepare_json(empty_tree.serialize()))
    assert empty.arena() is None


def test_protocol_timing_unchanged():
    sequence = WigglingRedDotProtocol().get_stim_sequence()
    assert [stimulus.duration for stimulus in sequence] == [30, 60]
    assert [stimulus.name for stimulus in sequence] == ["pause", "head_relative_dot"]


def _idle_display(app, calibrator):
    from PyQt5.QtWidgets import QWidget

    from stytra.stimulation.stimulus_display import StimDisplayWidget

    timer = QTimer()
    runner = SimpleNamespace(
        protocol=WigglingRedDotProtocol(),
        running=False,
        timer=timer,
        sig_timestep=timer.timeout,
    )
    cls = type("IdleDisplay", (StimDisplayWidget, QWidget), {})
    widget = cls(protocol_runner=runner, calibrator=calibrator, record_stim_framerate=None)
    widget.resize(640, 480)
    return widget, runner


def _gray(widget, x, y):
    return QColor(widget.grab().toImage().pixel(x, y)).red()


def test_idle_illumination_before_during_after_calibration(app):
    calibrator = CircleCalibrator()
    widget, runner = _idle_display(app, calibrator)

    assert _gray(widget, 10, 10) == 255
    assert _gray(widget, 320, 240) == 255

    calibrator.enabled = True
    assert _gray(widget, 10, 10) == 0

    calibrator.enabled = False
    calibrator.cam_to_proj = ((0.5, 0.0, 0.0), (0.0, 0.5, 0.0))
    calibrator.arena_center = (400.0, 300.0)
    calibrator.arena_radius = 200.0
    assert _gray(widget, 200, 150) == 255
    assert _gray(widget, 310, 150) == 255
    assert _gray(widget, 10, 10) == 255

    runner.protocol.illumination = 0
    assert _gray(widget, 200, 150) == 0
    widget.close()


def test_save_calibration_writes_file_and_hides_pattern(app, tmp_path):
    import json

    from stytra.gui.monitor_control import ProjectorAndCalibrationWidget

    calibrator = CircleCalibrator()
    calibrator.points = np.array([[0.0, 0.0], [80.0, 0.0], [0.0, 46.0]])
    calibrator.arena_center = _ARENA[:2]
    calibrator.arena_radius = _ARENA[2]
    calibrator.find_transform_matrix(_synthetic_arena_image())
    calibrator.enabled = True

    updates = []
    owner = SimpleNamespace(
        calibrator=calibrator,
        experiment=SimpleNamespace(
            base_dir=str(tmp_path),
            window_display=SimpleNamespace(
                widget_display=SimpleNamespace(update=lambda: updates.append(1))
            ),
        ),
        button_save_calib=pg.QtWidgets.QPushButton(),
        button_show_calib=pg.QtWidgets.QPushButton("Hide calibration"),
        sig_calibrating=SimpleNamespace(emit=lambda: None),
    )
    path = ProjectorAndCalibrationWidget.save_calibration(owner)

    assert path.parent == tmp_path / "calibrations"
    data = json.loads(path.read_text())
    assert np.allclose(data["cam_to_proj"], np.array(calibrator.cam_to_proj))
    assert np.allclose(data["points_cam"], calibrator.points_cam)
    assert data["arena_radius"] == _ARENA[2]
    assert not calibrator.enabled
    assert owner.button_show_calib.text() == "Show calibration"
    assert updates


def test_protocol_background_white_during_run(app):
    calibrator = CircleCalibrator()
    calibrator.mm_px = 0.2
    calibrator.cam_to_proj = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    calibrator.arena_center = (300.0, 200.0)
    calibrator.arena_radius = 150.0
    experiment = _FakeExperiment(
        calibrator, sample=SimpleNamespace(f0_x=300.0, f0_y=200.0, f0_theta=0.0)
    )

    for stimulus in WigglingRedDotProtocol().get_stim_sequence():
        stimulus._experiment = experiment
        stimulus._elapsed = 0.0
        stimulus.update()
        canvas = QImage(640, 480, QImage.Format_RGB32)
        canvas.fill(QColor(0, 0, 0))
        painter = QPainter(canvas)
        stimulus.paint(painter, 640, 480)
        painter.end()
        corner = QColor(canvas.pixel(5, 5))
        assert (corner.red(), corner.green(), corner.blue()) == (255, 255, 255)
        if stimulus.name == "head_relative_dot":
            ahead = QColor(canvas.pixel(275, 200))
            assert (ahead.red(), ahead.green(), ahead.blue()) == (255, 0, 0)


def test_save_clears_camera_markers(app, tmp_path):
    from PyQt5.QtWidgets import QPushButton

    from stytra.gui.monitor_control import ProjectorAndCalibrationWidget

    calibrator = CircleCalibrator()
    calibrator.points = np.array([[0.0, 0.0], [80.0, 0.0], [0.0, 46.0]])
    calibrator.arena_center = _ARENA[:2]
    calibrator.arena_radius = _ARENA[2]
    frame = _synthetic_arena_image()
    calibrator.find_transform_matrix(frame)
    calibrator.enabled = True

    view = _make_view(app, calibrator, frame)
    view.show_calibration(calibrator)
    assert len(view.points_calib.getData()[0]) == 3

    owner = SimpleNamespace(
        calibrator=calibrator,
        experiment=SimpleNamespace(
            base_dir=str(tmp_path),
            window_main=SimpleNamespace(camera_display=view),
            window_display=SimpleNamespace(
                widget_display=SimpleNamespace(update=lambda: None)
            ),
        ),
        button_save_calib=QPushButton(),
        button_show_calib=QPushButton(),
        sig_calibrating=SimpleNamespace(emit=lambda: None),
    )
    ProjectorAndCalibrationWidget.save_calibration(owner)
    assert len(view.points_calib.getData()[0]) == 0
    assert not calibrator.enabled
    view.close()


def _calib_owner(calibrator, base_dir):
    from PyQt5.QtWidgets import QPushButton

    return SimpleNamespace(
        calibrator=calibrator,
        experiment=SimpleNamespace(
            base_dir=str(base_dir),
            window_display=SimpleNamespace(
                widget_display=SimpleNamespace(update=lambda: None)
            ),
        ),
        button_save_calib=QPushButton(),
        button_load_calib=QPushButton(),
        button_show_calib=QPushButton("Hide calibration"),
        calibrator_len_spin=SimpleNamespace(update_display=lambda: None),
        sig_calibrating=SimpleNamespace(emit=lambda: None),
    )


def test_load_calibration_restores_saved_file(app, tmp_path):
    from stytra.gui.monitor_control import ProjectorAndCalibrationWidget

    saved = CircleCalibrator()
    saved.points = np.array([[0.0, 0.0], [80.0, 0.0], [0.0, 46.0]])
    saved.arena_center = _ARENA[:2]
    saved.arena_radius = _ARENA[2]
    saved.find_transform_matrix(_synthetic_arena_image())
    saved.length_px = 160
    saved.length_mm = 24.5
    path = ProjectorAndCalibrationWidget.save_calibration(_calib_owner(saved, tmp_path))

    loaded = CircleCalibrator()
    loaded.enabled = True
    owner = _calib_owner(loaded, tmp_path)
    assert ProjectorAndCalibrationWidget.load_calibration(owner, path) == path

    assert np.allclose(loaded.cam_to_proj, saved.cam_to_proj)
    assert np.allclose(loaded.proj_to_cam, saved.proj_to_cam)
    assert np.allclose(loaded.points_cam, saved.points_cam)
    assert loaded.mm_px == pytest.approx(saved.mm_px)
    assert loaded.length_mm == pytest.approx(24.5)
    assert loaded.arena() == pytest.approx(saved.arena())
    assert not loaded.enabled
    assert owner.button_show_calib.text() == "Show calibration"


def test_load_calibration_rejects_bad_file(app, tmp_path, monkeypatch):
    from stytra.gui import monitor_control

    errors = []
    monkeypatch.setattr(
        monitor_control.QMessageBox, "critical", lambda *a, **k: errors.append(a)
    )
    bad = tmp_path / "bad.json"
    bad.write_text('{"cam_to_proj": [[1, 0], [0, 1]], "proj_to_cam": null}')
    calibrator = CircleCalibrator()
    owner = _calib_owner(calibrator, tmp_path)
    assert monitor_control.ProjectorAndCalibrationWidget.load_calibration(owner, bad) is None
    assert errors
    assert calibrator.cam_to_proj is None


_LIVE_WHITE_FRAME = (
    Path(__file__).parents[4]
    / "results"
    / "stytra_test"
    / "wiggling_red_dot"
    / "261214_f0"
    / "135748_img.png"
)


@pytest.mark.skipif(not _LIVE_WHITE_FRAME.exists(), reason="live frame not available")
def test_axolotl_found_on_white_projector_frame():
    import cv2

    from stytra.experiments.fish_pipelines import AxolotlTrackingPipeline

    frame = cv2.imread(str(_LIVE_WHITE_FRAME), cv2.IMREAD_GRAYSCALE)
    pipeline = AxolotlTrackingPipeline()
    pipeline.setup()
    params = pipeline.fishtrack._params
    params.arena_x, params.arena_y, params.arena_r = 1069.7, 672.6, 574.9
    messages, output = pipeline.run(frame)

    assert any("fish" in m for m in messages)
    assert abs(output.f0_x - 622) < 15 and abs(output.f0_y - 995) < 15
    assert 2000 < output.biggest_area < 20000


def test_axolotl_still_animal_found_after_detection_gap(monkeypatch):
    import cv2

    import stytra.tracking.axolotl as axolotl
    from stytra.experiments.fish_pipelines import AxolotlTrackingPipeline

    frame = cv2.imread(str(_LIVE_WHITE_FRAME), cv2.IMREAD_GRAYSCALE)
    pipeline = AxolotlTrackingPipeline()
    pipeline.setup()
    params = pipeline.fishtrack._params
    params.arena_x, params.arena_y, params.arena_r = 1069.7, 672.6, 574.9
    centerline = axolotl.axolotl_centerline
    for i in range(700):
        lost = 100 <= i < 500
        monkeypatch.setattr(
            axolotl, "axolotl_centerline", (lambda *a: None) if lost else centerline
        )
        messages, output = pipeline.run(frame)
    assert not np.isnan(output.body_x)
    assert abs(output.f0_x - 622) < 15 and abs(output.f0_y - 995) < 15
    assert output.biggest_area > 4000


def test_axolotl_median_background_tracks_moving_dark_animal():
    import cv2

    from stytra.experiments.fish_pipelines import AxolotlTrackingPipeline

    yy, xx = np.mgrid[:600, :600]
    floor = (200 - 0.1 * xx).astype(np.uint8)
    pipeline = AxolotlTrackingPipeline()
    pipeline.setup()
    node = pipeline.fishtrack
    params = node._params
    params.arena_x, params.arena_y, params.arena_r = 300.0, 300.0, 280.0
    params.fish_area = (300, 20000)
    for i in range(120):
        frame = floor.copy()
        cx = 150 + 2 * i
        cv2.ellipse(frame, (cx, 300), (60, 10), 0, 0, 360, 60, -1)
        cv2.circle(frame, (cx + 55, 300), 16, 60, -1)
        messages, output = pipeline.run(frame)
        assert abs(output.f0_x - (cx + 70)) < 10 and abs(output.f0_y - 300) < 10

    assert node.background.median_small is not None
    x0, y0, (h, w) = node.background.key
    sub = floor[y0 : y0 + h, x0 : x0 + w]
    background, ready = node.background.get(sub, None, node.background.key)
    assert ready
    rows = slice(250 - y0, 350 - y0)
    deviation = background[rows].astype(int) - sub[rows]
    assert deviation.min() >= -3 and deviation.max() <= 8


def test_arena_roi_synced_to_axolotl_tracking(app):
    from stytra.experiments.fish_pipelines import AxolotlTrackingPipeline
    from stytra.experiments.tracking_experiments import TrackingExperiment

    pipeline = AxolotlTrackingPipeline()
    pipeline.setup()
    calibrator = CircleCalibrator()
    owner = SimpleNamespace(calibrator=calibrator, pipeline=pipeline)
    TrackingExperiment._sync_arena_to_tracking(owner)

    params = pipeline.fishtrack._params
    assert params.arena_r == 0.0
    pipeline.serialize_changed_params()

    calibrator.arena_center = (975.0, 868.0)
    calibrator.arena_radius = 550.0
    assert (params.arena_x, params.arena_y, params.arena_r) == (975.0, 868.0, 550.0)
    sent = pipeline.serialize_changed_params()
    node_changes = next(v for v in sent.values() if "arena_r" in v)
    assert node_changes["arena_r"] == 550.0


def test_overlay_ignores_extra_columns_and_uses_body_length():
    from collections import namedtuple
    from stytra.gui.camera_display import _fish_overlay_data, _tail_points_from_coords
    from stytra.tracking.fish import _fish_column_names

    names = _fish_column_names(0, 3) + ["biggest_area", "body_x", "body_y", "body_length"]
    row = namedtuple("t", names)(100.0, 0, 50.0, 0, 0.0, 0, 0.0, 0.0, 0.0, 5000.0, 90.0, 50.0, 40.0)
    rows, seglen = _fish_overlay_data(tuple(row), row._fields, 1, 250.0, 4)
    assert rows.shape == (1, 9) and seglen == 10.0
    ys, xs = _tail_points_from_coords(rows, seglen)
    assert np.allclose(xs[-1], 140.0) and np.allclose(ys[-1], 50.0)

    fish_names = _fish_column_names(0, 3) + ["biggest_area"]
    fish_row = tuple(range(len(fish_names)))
    rows, seglen = _fish_overlay_data(fish_row, fish_names, 1, 250.0, 4)
    assert rows.shape == (1, 9) and seglen == 62.5


def _fixed_bg_pipeline(fix, n_frames=6, interval=5):
    from stytra.experiments.fish_pipelines import AxolotlTrackingPipeline

    pipeline = AxolotlTrackingPipeline()
    pipeline.setup()
    params = pipeline.fishtrack._params
    params.arena_x, params.arena_y, params.arena_r = 200.0, 200.0, 190.0
    params.fix_background, params.bg_n_frames, params.bg_interval = fix, n_frames, interval
    params.fish_area = (300, 20000)
    params.bg_threshold, params.fallback, params.fallback_bg_threshold = 25, "absolute", 30
    params.invert, params.arena_margin = True, 15
    return pipeline


def _animal_frame(cx, floor=200):
    frame = np.full((400, 400), floor, np.uint8)
    cv2.ellipse(frame, (cx, 200), (60, 10), 0, 0, 360, 60, -1)
    cv2.circle(frame, (cx + 55, 200), 16, 60, -1)
    return frame


def test_fixed_background_is_frozen_after_collection():
    pipeline = _fixed_bg_pipeline(True)
    method = pipeline.fishtrack
    for i in range(6 * 5 + 5):
        _, out = pipeline.run(_animal_frame(150 + i))
    assert method.fixed_background.complete(6)
    frozen = method.fixed_background.median_small.copy()
    assert abs(int(frozen[25, 25]) - 200) < 3
    assert not np.isnan(out.f0_x)

    for _ in range(200):
        pipeline.run(_animal_frame(150, floor=150))
    assert np.array_equal(method.fixed_background.median_small, frozen)
    assert abs(int(method.background.median_small[25, 25]) - 150) < 3


def test_dynamic_mode_still_updates_and_fixed_is_still_built():
    pipeline = _fixed_bg_pipeline(False)
    method = pipeline.fishtrack
    for i in range(6 * 5 + 5):
        pipeline.run(_animal_frame(150 + i))
    assert method.fixed_background.complete(6)
    for _ in range(200):
        _, out = pipeline.run(_animal_frame(150, floor=150))
    assert abs(int(method.background.median_small[25, 25]) - 150) < 3
    assert not np.isnan(out.f0_x)


def test_fixed_background_param_and_diagnostic_in_gui(app):
    from lightparam.gui import ParameterGui
    from stytra.experiments.fish_pipelines import AxolotlTrackingPipeline

    pipeline = AxolotlTrackingPipeline()
    pipeline.setup()
    method = pipeline.fishtrack
    names = list(ParameterGui(method._params).param_widgets)
    assert names[names.index("invert") + 1] == "fix_background"
    assert "fixed_background" in method.diagnostic_image_options
    method.set_diagnostic = "fixed_background"
    pipeline.run(_animal_frame(150))
    assert method.diagnostic_image is not None and method.diagnostic_image.max() > 150
