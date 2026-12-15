from PyQt5.QtCore import Qt, QRectF, pyqtSignal
from PyQt5.QtWidgets import QLabel, QWidget, QHBoxLayout, QPushButton

import numpy as np
import pyqtgraph as pg

from stytra.calibration import CircleCalibrator, CrossCalibrator, CalibrationException
from stytra.stimulation.stimulus_display import StimDisplayWidget
from PyQt5.QtWidgets import QVBoxLayout, QMessageBox, QFileDialog
from lightparam.gui import ControlSpin

import cv2
import json
import logging
from datetime import datetime
from pathlib import Path


class ProjectorViewer(pg.GraphicsLayoutWidget):
    """Widget that displays the whole projector screen and allows
     configuring the stimulus display window

    Parameters
    ----------

    Returns
    -------

    """

    sig_dim_changed = pyqtSignal(tuple)

    def __init__(self, *args, display_size=(1280, 800), display, **kwargs):
        super().__init__(*args, **kwargs)

        self.display = display

        self.view_box = pg.ViewBox(invertY=True, lockAspect=1, enableMouse=False)
        self.addItem(self.view_box)

        self.roi_box = pg.ROI(
            maxBounds=QRectF(0, 0, display_size[0], display_size[1]),
            size=display.size,
            pos=display.pos,
        )

        self.roi_box.addScaleHandle([0, 0], [1, 1])
        self.roi_box.addScaleHandle([1, 1], [0, 0])
        self.roi_box.sigRegionChanged.connect(self.set_param_val)
        self.display.sig_param_changed.connect(self.set_roi)
        self.view_box.addItem(self.roi_box)
        self.view_box.setRange(
            QRectF(0, 0, display_size[0], display_size[1]),
            update=True,
            disableAutoRange=True,
        )
        self.view_box.addItem(
            pg.ROI(
                pos=(1, 1),
                size=(display_size[0] - 1, display_size[1] - 1),
                movable=False,
                pen=(80, 80, 80),
            )
        )

        self.calibration_points = pg.ScatterPlotItem(pen=(255, 0, 0), brush=None)
        self.calibration_frame = pg.PlotCurveItem(
            brush=(120, 10, 10), pen=(200, 10, 10), fill_level=1
        )

        self.camera_image = pg.ImageItem()

        self.view_box.addItem(self.calibration_frame)
        self.view_box.addItem(self.camera_image)
        self.view_box.addItem(self.calibration_points)

        self.setting_param_val = False

        self.set_param_val()

    def set_roi(self):
        """ """
        if not self.setting_param_val:
            self.roi_box.setPos(self.display.pos)
            self.roi_box.setSize(self.display.size)

    def set_param_val(self):
        """ """
        self.setting_param_val = True
        size = tuple([int(p) for p in self.roi_box.size()])
        self.display.size = size
        self.sig_dim_changed.emit(size)

        self.display.pos = tuple([int(p) for p in self.roi_box.pos()])
        self.setting_param_val = False

    def display_calibration_pattern(
        self, calibrator, camera_resolution=(480, 640), image=None
    ):
        """

        Parameters
        ----------
        calibrator :

        camera_resolution :
             (Default value = (480)
        640) :

        image :
             (Default value = None)

        Returns
        -------

        """
        cw = camera_resolution[0]
        ch = camera_resolution[1]
        points_cam = np.array([[0, 0], [0, cw], [ch, cw], [ch, 0], [0, 0]])
        x0, y0 = self.roi_box.pos()

        try:
            points_calib = np.pad(
                calibrator.points, ((0, 0), (0, 1)), mode="constant", constant_values=1
            )
            self.calibration_points.setData(
                x=points_calib[:, 0] + x0, y=points_calib[:, 1] + y0
            )
        except ValueError:
            pass

        try:
            if calibrator.cam_to_proj is not None:
                points_cam = np.pad(
                    points_cam, ((0, 0), (0, 1)), mode="constant", constant_values=1
                )
                points_proj = points_cam @ np.array(calibrator.cam_to_proj).T

                self.calibration_frame.setData(
                    x=points_proj[:, 0] + x0, y=points_proj[:, 1] + y0
                )

            if image is not None and calibrator.cam_to_proj is not None:
                tr_im = cv2.warpAffine(
                    image,
                    np.array(calibrator.cam_to_proj).astype(np.float64),
                    dsize=tuple([int(p) for p in self.roi_box.size()]),
                )
                self.camera_image.setImage(tr_im)
                self.camera_image.setRect(
                    QRectF(
                        self.roi_box.pos().x(),
                        self.roi_box.pos().y(),
                        self.roi_box.size().x(),
                        self.roi_box.size().y(),
                    )
                )

        except ValueError:
            pass

    def display_stimulus(self, calibrator, camera_resolution=(480, 640), image=None):
        cw = camera_resolution[0]
        ch = camera_resolution[1]
        points_cam = np.array([[0, 0], [0, cw], [ch, cw], [ch, 0], [0, 0]])
        x0, y0 = self.roi_box.pos()

        try:
            points_calib = np.pad(
                calibrator.points, ((0, 0), (0, 1)), mode="constant", constant_values=1
            )
            self.calibration_points.setData(
                x=points_calib[:, 0] + x0, y=points_calib[:, 1] + y0
            )
        except ValueError:
            pass

        try:
            if calibrator.cam_to_proj is not None:
                points_cam = np.pad(
                    points_cam, ((0, 0), (0, 1)), mode="constant", constant_values=1
                )
                points_proj = points_cam @ np.array(calibrator.cam_to_proj).T

                self.calibration_frame.setData(
                    x=points_proj[:, 0] + x0, y=points_proj[:, 1] + y0
                )

            if image is not None and calibrator.cam_to_proj is not None:
                tr_im = cv2.warpAffine(
                    image,
                    np.array(calibrator.cam_to_proj).astype(np.float64),
                    dsize=tuple([int(p) for p in self.roi_box.size()]),
                )
                self.camera_image.setImage(tr_im)
                self.camera_image.setRect(
                    QRectF(
                        self.roi_box.pos().x(),
                        self.roi_box.pos().y(),
                        self.roi_box.size().x(),
                        self.roi_box.size().y(),
                    )
                )

        except ValueError:
            pass


class ProjectorAndCalibrationWidget(QWidget):
    """ """

    sig_calibrating = pyqtSignal()

    def __init__(self, experiment, **kwargs):
        """Instantiate the widget that controls the display on the projector

        :param experiment: Experiment class with calibrator and display window
        """
        super().__init__(**kwargs)
        self.experiment = experiment
        self.calibrator = experiment.calibrator
        self.container_layout = QVBoxLayout()
        self.container_layout.setContentsMargins(0, 0, 0, 0)

        self.widget_proj_viewer = ProjectorViewer(display=experiment.window_display)
        self.container_layout.addWidget(self.widget_proj_viewer)

        self.widget_proj_viewer.sig_dim_changed.connect(self.update_size)

        self.layout_calibrate = QHBoxLayout()
        self.button_show_calib = QPushButton("Show calibration")
        self.button_show_calib.clicked.connect(self.toggle_calibration)

        if isinstance(experiment.calibrator, CircleCalibrator):
            self.button_calibrate = QPushButton("Calibrate")
            self.button_calibrate.clicked.connect(self.calibrate)
            self.layout_calibrate.addWidget(self.button_calibrate)

        self.layout_calibrate.addWidget(self.button_show_calib)

        if isinstance(experiment.calibrator, CircleCalibrator):
            self.button_save_calib = QPushButton("Save")
            self.button_save_calib.setToolTip(
                "Save the calibration to a file and light the arena again"
            )
            self.button_save_calib.clicked.connect(self.save_calibration)
            self.layout_calibrate.addWidget(self.button_save_calib)

            self.button_load_calib = QPushButton("Load")
            self.button_load_calib.setToolTip("Restore a saved calibration file")
            self.button_load_calib.clicked.connect(lambda: self.load_calibration())
            self.layout_calibrate.addWidget(self.button_load_calib)

        self.label_calibrate = QLabel(self.calibrator.length_to_measure)
        self.label_calibrate.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.layout_calibrate.addWidget(self.label_calibrate)

        self.calibrator_len_spin = ControlSpin(self.calibrator, "length_mm")

        self.layout_calibrate.addWidget(self.calibrator_len_spin)

        self.layout_calibrate.setContentsMargins(12, 0, 12, 12)
        self.container_layout.addLayout(self.layout_calibrate)
        self.setLayout(self.container_layout)

    def update_size(self, size):
        self.calibrator.set_pixel_scale(size[0], size[1])
        self.calibrator_len_spin.update_display()

    def toggle_calibration(self):
        """ """
        if isinstance(self.calibrator, CircleCalibrator):
            _, frame = self.experiment.frame_dispatcher.gui_queue.get()
            self.widget_proj_viewer.display_calibration_pattern(
                self.calibrator, frame.shape, frame
            )
        self.calibrator.toggle()
        if self.calibrator.enabled:
            self.button_show_calib.setText("Hide calibration")
        else:
            self.button_show_calib.setText("Show calibration")
        self.sig_calibrating.emit()
        self.experiment.window_display.widget_display.update()

    def save_calibration(self):
        """Write the current calibration to a JSON file, then hide the pattern."""
        if self.calibrator.cam_to_proj is None or self.calibrator.points_cam is None:
            QMessageBox.warning(
                self, "Save calibration", "Run Calibrate successfully before saving."
            )
            return

        def plain(value):
            if value is None:
                return None
            return np.asarray(value, dtype=float).tolist()

        data = dict(
            saved_at=datetime.now().isoformat(timespec="seconds"),
            cam_to_proj=plain(self.calibrator.cam_to_proj),
            proj_to_cam=plain(self.calibrator.proj_to_cam),
            points_proj=plain(self.calibrator.points),
            points_cam=plain(self.calibrator.points_cam),
            triangle_length=plain(self.calibrator.triangle_length),
            length_mm=plain(self.calibrator.length_mm),
            length_px=plain(self.calibrator.length_px),
            mm_px=plain(self.calibrator.mm_px),
            arena_center=plain(self.calibrator.arena_center),
            arena_radius=plain(self.calibrator.arena_radius),
        )
        folder = Path(self.experiment.base_dir) / "calibrations"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "calibration_{}.json".format(
            datetime.now().strftime("%Y%m%d_%H%M%S")
        )
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        logging.info("Calibration saved to {}".format(path))
        self.button_save_calib.setToolTip("Last saved: {}".format(path))

        if self.calibrator.enabled:
            self.calibrator.enabled = False
            self.button_show_calib.setText("Show calibration")
            self.sig_calibrating.emit()
        camera_display = getattr(
            getattr(self.experiment, "window_main", None), "camera_display", None
        )
        points_calib = getattr(camera_display, "points_calib", None)
        if points_calib is not None:
            points_calib.setData([])
        self.experiment.window_display.widget_display.update()
        return path

    def load_calibration(self, path=None):
        """Restore a calibration JSON written by Save, then light the screen."""
        if path is None:
            folder = Path(self.experiment.base_dir) / "calibrations"
            path, _ = QFileDialog.getOpenFileName(
                self,
                "Load calibration",
                str(folder if folder.is_dir() else self.experiment.base_dir),
                "Calibration (*.json)",
            )
            if not path:
                return None
        path = Path(path)

        try:
            with open(path) as f:
                data = json.load(f)
            cam_to_proj = np.array(data["cam_to_proj"], dtype=float)
            proj_to_cam = np.array(data["proj_to_cam"], dtype=float)
            if cam_to_proj.shape != (2, 3) or proj_to_cam.shape != (2, 3):
                raise ValueError("transform matrices must be 2x3")
            if not (np.all(np.isfinite(cam_to_proj)) and np.all(np.isfinite(proj_to_cam))):
                raise ValueError("transform matrices contain invalid numbers")
            mm_px = float(data["mm_px"])
        except (OSError, ValueError, KeyError, TypeError) as e:
            logging.exception("Could not load calibration {}".format(path))
            QMessageBox.critical(
                self, "Load calibration", "Could not load {}:\n{}".format(path, e)
            )
            return None

        c = self.calibrator
        if data.get("triangle_length") is not None:
            c.triangle_length = int(data["triangle_length"])
        if data.get("length_px") is not None:
            c.length_px = data["length_px"]
        if data.get("length_mm") is not None:
            c.length_mm = float(data["length_mm"])
        c.mm_px = mm_px
        c.cam_to_proj = c.arr_to_tuple(cam_to_proj)
        c.proj_to_cam = c.arr_to_tuple(proj_to_cam)
        if data.get("points_proj") is not None:
            c.points = np.array(data["points_proj"], dtype=float)
        if data.get("points_cam") is not None:
            c.points_cam = np.array(data["points_cam"], dtype=float)
        if data.get("arena_center") is not None and data.get("arena_radius") is not None:
            c.arena_center = tuple(float(v) for v in data["arena_center"])
            c.arena_radius = float(data["arena_radius"])

        logging.info("Calibration loaded from {}".format(path))
        self.button_load_calib.setToolTip("Last loaded: {}".format(path))
        self.calibrator_len_spin.update_display()

        if c.enabled:
            c.enabled = False
            self.button_show_calib.setText("Show calibration")
            self.sig_calibrating.emit()
        camera_display = getattr(
            getattr(self.experiment, "window_main", None), "camera_display", None
        )
        points_calib = getattr(camera_display, "points_calib", None)
        if points_calib is not None:
            points_calib.setData([])
        self.experiment.window_display.widget_display.update()
        return path

    def calibrate(self):
        """ """
        _, frame = self.experiment.frame_dispatcher.gui_queue.get()

        try:
            self.calibrator.find_transform_matrix(frame)
        except CalibrationException as calibration_exception:
            exception_message = str(calibration_exception)

            # Log the exception
            logging.exception(exception_message)

            # Display an error window to inform the user
            error_box = QMessageBox()
            error_box.setIcon(QMessageBox.Critical)
            error_box.setText(exception_message)
            error_box.setWindowTitle("CalibrationException")

            # Block until user interacts
            error_box.exec_()

            return

        logging.info(
            "Calibration dots (camera px): {}".format(
                np.round(self.calibrator.points_cam, 1).tolist()
            )
        )
        camera_display = getattr(
            getattr(self.experiment, "window_main", None), "camera_display", None
        )
        if hasattr(camera_display, "show_calibration"):
            camera_display.show_calibration(self.calibrator)

        self.widget_proj_viewer.display_calibration_pattern(
            self.calibrator, frame.shape, frame
        )
