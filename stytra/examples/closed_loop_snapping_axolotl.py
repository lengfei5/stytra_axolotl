import numpy as np
import pandas as pd
from PyQt5.QtCore import QPointF, QRect, Qt
from PyQt5.QtGui import QBrush, QColor, QPainter, QPainterPath, QTransform
from lightparam import Param

from stytra import Stytra
from stytra.stimulation import Protocol
from stytra.stimulation.stimuli import FullFieldVisualStimulus, VisualStimulus
from stytra.utilities import save_df

REQUIRES_EXTERNAL_HARDWARE = True


# Map the camera-space arena circle into projector coordinates as a QPainterPath, or None.
def arena_path_projector(calibrator):
    if calibrator is None:
        return None

    arena_fn = getattr(calibrator, "arena", None)
    if arena_fn is None:
        return None
    arena = arena_fn()
    if arena is None:
        return None

    cam_to_proj = calibrator.cam_to_proj
    if cam_to_proj is None:
        return None
    projmat = np.array(cam_to_proj, dtype=float)
    if projmat.shape != (2, 3) or not np.all(np.isfinite(projmat)):
        return None

    cx, cy, r = arena
    transform = QTransform(
        projmat[0, 0],
        projmat[1, 0],
        projmat[0, 1],
        projmat[1, 1],
        projmat[0, 2],
        projmat[1, 2],
    )
    path = QPainterPath()
    path.addEllipse(QPointF(cx, cy), r, r)
    return transform.map(path)


# Per-step dot positions and distances, saved by the experiment as <session>_dot_log.
class DotLog:
    name = "dot_log"
    columns = [
        "t",
        "dot_x",
        "dot_y",
        "dot_x_proj",
        "dot_y_proj",
        "dist_nose_mm",
        "dist_body_mm",
    ]

    def __init__(self):
        self.rows = []

    def reset(self):
        self.rows = []

    def append(self, row):
        self.rows.append(row)

    def is_empty(self):
        return len(self.rows) == 0

    # Write the rows with Stytra's log writer; returns the file name.
    def save(self, path, format="csv"):
        return save_df(pd.DataFrame(self.rows, columns=self.columns), path, format)


# Draws a red dot ahead of the tracked head in projector coordinates, clipped to the arena.
class HeadRelativeDotStimulus(VisualStimulus):
    # Store the offset, wiggle and radius settings and set the stimulus name.
    def __init__(
        self,
        *args,
        forward_offset=5.0,
        lateral_amplitude=1.0,
        lateral_frequency=1.0,
        dot_radius=0.5,
        background=255,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.background = int(background)
        self.forward_offset = forward_offset
        self.lateral_amplitude = lateral_amplitude
        self.lateral_frequency = lateral_frequency
        self.dot_radius = dot_radius
        self.color = (255, 0, 0)
        self.name = "head_relative_dot"
        self.saved_log = DotLog()
        self._geometry = None

    # Clear the dot log at the start of each run.
    def start(self):
        super().start()
        self.saved_log.reset()
        self._geometry = None

    # Each protocol step: recompute the dot from the latest tracking and log it.
    def update(self):
        super().update()
        self._geometry = self._dot_geometry()
        self.saved_log.append(self._log_row(self._geometry))

    # Row of DotLog.columns: dot in camera/projector pixels and distances to nose and body (mm).
    def _log_row(self, geometry):
        t = getattr(getattr(self._experiment, "protocol_runner", None), "t", np.nan)
        row = [t] + [np.nan] * (len(DotLog.columns) - 1)
        if geometry is None:
            return row
        centre, _ = geometry
        calibrator = self._experiment.calibrator
        mm_px = calibrator.mm_px
        cam_to_proj = np.array(calibrator.cam_to_proj, dtype=float)
        sample = self._experiment.acc_tracking.stored_data[-1]
        nose_cam = np.array([sample.f0_x, sample.f0_y], dtype=float)
        body_cam = np.array(
            [getattr(sample, "body_x", np.nan), getattr(sample, "body_y", np.nan)],
            dtype=float,
        )
        proj_to_cam = calibrator.proj_to_cam
        if proj_to_cam is not None:
            dot_cam = np.array(proj_to_cam, dtype=float) @ np.array([*centre, 1.0])
        else:
            dot_cam = np.array([np.nan, np.nan])

        def dist_mm(point_cam):
            point_proj = cam_to_proj @ np.array([*point_cam, 1.0])
            return float(np.hypot(*(centre - point_proj)) * mm_px)

        row[1:] = [*dot_cam, *centre, dist_mm(nose_cam), dist_mm(body_cam)]
        return row

    # Return (centre, radius) in projector pixels from the latest tracking sample, or None.
    def _dot_geometry(self):
        experiment = self._experiment
        calibrator = getattr(experiment, "calibrator", None)
        if calibrator is None:
            return None

        mm_px = calibrator.mm_px
        if mm_px is None or not np.isfinite(mm_px) or mm_px <= 0:
            return None

        cam_to_proj = calibrator.cam_to_proj
        if cam_to_proj is None:
            return None
        projmat = np.array(cam_to_proj, dtype=float)
        if projmat.shape != (2, 3) or not np.all(np.isfinite(projmat)):
            return None

        acc_tracking = getattr(experiment, "acc_tracking", None)
        if acc_tracking is None or len(acc_tracking.stored_data) == 0:
            return None
        sample = acc_tracking.stored_data[-1]

        head = np.array([sample.f0_x, sample.f0_y], dtype=float)
        theta = sample.f0_theta
        if not np.all(np.isfinite(head)) or not np.isfinite(theta):
            return None

        # Tracking points from head to tail; reverse it to place the dot ahead of the nose.
        forward = np.array([np.cos(theta + np.pi), np.sin(theta + np.pi)])
        head_proj = projmat @ np.array([head[0], head[1], 1.0])
        forward_proj = projmat[:, :2] @ forward
        norm = np.hypot(forward_proj[0], forward_proj[1])
        if not np.isfinite(norm) or norm <= 0:
            return None
        forward_proj = forward_proj / norm
        lateral_proj = np.array([-forward_proj[1], forward_proj[0]])

        lateral = self.lateral_amplitude * np.sin(
            2 * np.pi * self.lateral_frequency * self._elapsed
        )
        centre = head_proj + (
            self.forward_offset * forward_proj + lateral * lateral_proj
        ) / mm_px
        if not np.all(np.isfinite(centre)):
            return None
        return centre, self.dot_radius / mm_px

    # Return the arena circle mapped into projector coordinates as a QPainterPath, or None.
    def _arena_path(self):
        return arena_path_projector(getattr(self._experiment, "calibrator", None))

    # Fill the display with the background level, clip to the arena and draw the dot.
    def paint(self, p, w, h):
        p.setPen(Qt.NoPen)
        level = self.background
        p.setBrush(QBrush(QColor(level, level, level)))
        self.clip(p, w, h)
        p.drawRect(QRect(-1, -1, w + 2, h + 2))

        arena_path = self._arena_path()
        geometry = self._geometry
        if arena_path is None or geometry is None:
            return

        centre, radius = geometry
        p.save()
        p.setClipPath(arena_path, Qt.IntersectClip)
        p.setRenderHint(QPainter.Antialiasing)
        p.setBrush(QBrush(QColor(*self.color)))
        p.drawEllipse(QPointF(centre[0], centre[1]), radius, radius)
        p.restore()


# Protocol exposing dot settings as params and building a pause/dot/pause/dot sequence.
class WigglingRedDotProtocol(Protocol):
    name = "wiggling_red_dot"

    stytra_config = dict(
        display=dict(min_framerate=50),
        tracking=dict(method="axolotl", embedded=False, estimator="position"),
        camera={},
    )

    # Define the four unit-annotated Param controls for the dot.
    def __init__(self):
        super().__init__()
        self.forward_offset = Param(5.0, (0.0, 100.0), unit="mm")
        self.lateral_amplitude = Param(1.0, (0.0, 50.0), unit="mm")
        self.lateral_frequency = Param(1.0, (0.0, 20.0), unit="Hz")
        self.dot_radius = Param(0.5, (0.01, 20.0), unit="mm")
        self.illumination = Param(255, (0, 255))

    # Light the whole projector screen while no protocol runs.
    def paint_idle(self, p, w, h, calibrator):
        if self.illumination <= 0:
            return
        level = int(self.illumination)
        p.save()
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(QColor(level, level, level)))
        p.drawRect(QRect(-1, -1, w + 2, h + 2))
        p.restore()

    # Build the stimulus list from the current param values.
    def get_stim_sequence(self):
        dot_kwargs = dict(
            forward_offset=self.forward_offset,
            lateral_amplitude=self.lateral_amplitude,
            lateral_frequency=self.lateral_frequency,
            dot_radius=self.dot_radius,
            background=self.illumination,
        )
        return [
            self._blank(30),
            HeadRelativeDotStimulus(duration=60, **dot_kwargs),
        ]

    # Full-field "pause" at the illumination level instead of Stytra's black Pause.
    def _blank(self, duration):
        level = int(self.illumination)
        blank = FullFieldVisualStimulus(duration=duration, color=(level, level, level))
        blank.name = "pause"
        return blank


if __name__ == "__main__":
    Stytra(protocol=WigglingRedDotProtocol())
