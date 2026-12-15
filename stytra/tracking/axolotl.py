from collections import deque, namedtuple
from functools import lru_cache
from itertools import chain

import cv2
import numpy as np
from lightparam import Param
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order
from skimage.morphology import skeletonize

from stytra.tracking.fish import Fishes, _fish_column_names, points_to_angles
from stytra.tracking.pipelines import ImageToDataNode, NodeOutput


# Shortest skeleton path between two (row, col) endpoints, as an (N, 2) array.
def _skeleton_path(skeleton, start, end):
    points = np.argwhere(skeleton)
    n = len(points)
    if n < 2:
        return None
    h, w = skeleton.shape
    index = np.full((h + 2, w + 2), -1, np.int64)
    index[points[:, 0] + 1, points[:, 1] + 1] = np.arange(n)
    rows, cols = [], []
    for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
        j = index[points[:, 0] + 1 + dy, points[:, 1] + 1 + dx]
        ok = j >= 0
        rows.append(np.nonzero(ok)[0])
        cols.append(j[ok])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    graph = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    i_start = int(np.argmin(np.sum((points - start) ** 2, axis=1)))
    i_end = int(np.argmin(np.sum((points - end) ** 2, axis=1)))
    _, previous = breadth_first_order(
        graph, i_start, directed=False, return_predecessors=True
    )
    if i_end != i_start and previous[i_end] < 0:
        return None
    path = [i_end]
    while path[-1] != i_start:
        path.append(previous[path[-1]])
    return points[path[::-1]].astype(float)


# Head-to-tail polyline in local (x, y) pixels, resampled to n_points if given.
def axolotl_centerline(component, n_points=None):
    ys, xs = np.nonzero(component)
    if len(xs) < 2:
        return None
    pixels = np.stack([xs, ys], axis=1).astype(float)
    centre = pixels.mean(axis=0)
    values, vectors = np.linalg.eigh(np.cov((pixels - centre).T))
    axis = vectors[:, np.argmax(values)]
    projection = (pixels - centre) @ axis
    head_end = pixels[projection >= np.percentile(projection, 98)].mean(axis=0)
    tail_end = pixels[projection <= np.percentile(projection, 2)].mean(axis=0)
    tail_tip = pixels[np.argmin(projection)]
    path = _skeleton_path(
        skeletonize(component > 0), head_end[::-1], tail_end[::-1]
    )
    if path is None or len(path) < 2:
        return None
    width = cv2.distanceTransform(component.astype(np.uint8), cv2.DIST_L2, 5)
    widths = np.array([width[int(y), int(x)] for y, x in path])
    k = max(2, len(path) // 5)
    # Treat the wider end as the head; no eye landmarks are needed.
    if widths[:k].mean() < widths[-k:].mean():
        path = path[::-1]
        head_end, tail_end = tail_end, head_end
        tail_tip = pixels[np.argmax(projection)]
    polyline = np.vstack([head_end, path[:, ::-1], tail_tip])
    if n_points is None:
        return polyline
    arc = np.concatenate(
        [[0.0], np.cumsum(np.linalg.norm(np.diff(polyline, axis=0), axis=1))]
    )
    targets = np.linspace(0.0, arc[-1], n_points)
    return np.stack(
        [
            np.interp(targets, arc, polyline[:, 0]),
            np.interp(targets, arc, polyline[:, 1]),
        ],
        axis=1,
    )


# Filled arena disk of the given crop shape, cached because the arena rarely changes.
@lru_cache(maxsize=4)
def _arena_disk(shape, cx, cy, r):
    disk = np.zeros(shape, np.uint8)
    cv2.circle(disk, (cx, cy), r, 1, -1)
    disk.setflags(write=False)
    return disk


# Crop the frame to the arena: returns (sub, inside 0/1 mask, x0, y0); whole frame if no arena.
def _arena_crop(gray, arena, margin, min_size=16):
    h, w = gray.shape
    cx, cy, r = arena
    if r > margin:
        rr = r - margin
        x0, y0 = max(int(cx - rr), 0), max(int(cy - rr), 0)
        x1, y1 = min(int(np.ceil(cx + rr)) + 1, w), min(int(np.ceil(cy + rr)) + 1, h)
        if x1 - x0 >= min_size and y1 - y0 >= min_size:
            inside = _arena_disk(
                (y1 - y0, x1 - x0), int(round(cx - x0)), int(round(cy - y0)), int(rr)
            )
            return gray[y0:y1, x0:x1], inside, x0, y0
    return gray, np.ones(gray.shape, np.uint8), 0, 0


# Area-downsample by an integer factor, cropping to a multiple of it (OpenCV's fast path).
def _shrink(image, scale):
    h, w = max(image.shape[0] // scale, 1), max(image.shape[1] // scale, 1)
    return cv2.resize(image[: h * scale, : w * scale], (w, h), interpolation=cv2.INTER_AREA)


# Single-frame floor estimate (max filter hides the dark animal); used until the median is ready.
def _floor_estimate(sub, inside, scale=8):
    small = _shrink(sub, scale)
    small[_shrink(inside, scale) == 0] = 0
    floor = cv2.dilate(small, np.ones((15, 15), np.uint8))
    floor = cv2.blur(floor, (5, 5))
    return cv2.resize(floor, (sub.shape[1], sub.shape[0]), interpolation=cv2.INTER_LINEAR)


# One-frame intensity mask as in axolotl_tracking_batch_v1.3.beta.ipynb: Gaussian blur, then an
# absolute or quantile threshold inside the arena. For a dark animal (invert) the quantile is
# mirrored, e.g. 0.995 keeps the darkest 0.5 % of arena pixels. Returns (mask, threshold used).
def intensity_mask(sub, inside, invert, method, intensity, quantile):
    blur = cv2.GaussianBlur(sub, (5, 5), 0)
    if method == "quantile":
        cdf = np.cumsum(cv2.calcHist([blur], [0], inside, [256], [0, 256]).ravel())
        if cdf[-1] == 0:
            return np.zeros(sub.shape, np.uint8), 0
        target = (1.0 - quantile if invert else quantile) * cdf[-1]
        intensity = int(min(np.searchsorted(cdf, target), 255))
    selected = blur <= intensity if invert else blur > intensity
    return (selected & (inside > 0)).astype(np.uint8), int(intensity)


# Median-of-frames background with the tracked animal masked out of every new sample.
class MedianBackground:
    def __init__(self, scale=4, min_samples=5):
        self.scale = scale
        self.min_samples = min_samples
        self.reset()

    def reset(self, key=None):
        self.samples = deque()
        self.median_small = None
        self.key = key
        self.n_seen = 0
        self.full = None
        self.stack = None
        self.building = None
        self.next_row = 0

    # Background for this crop: the frame median once enough samples exist, else a floor estimate.
    def get(self, sub, inside, key):
        if key != self.key:
            self.reset(key)
        if self.median_small is None:
            return _floor_estimate(sub, inside), False
        if self.full is None:
            h, w = self.median_small.shape
            full = cv2.resize(
                self.median_small, (w * self.scale, h * self.scale), interpolation=cv2.INTER_LINEAR
            )
            self.full = cv2.copyMakeBorder(
                full, 0, sub.shape[0] - full.shape[0], 0, sub.shape[1] - full.shape[1],
                cv2.BORDER_REPLICATE,
            )
        return self.full, True

    # Compute the median of `rows` more rows of the pending stack; publish it when complete.
    def _advance_median(self, rows):
        if self.stack is None:
            return
        stop = min(self.next_row + rows, self.stack.shape[1])
        k = self.stack.shape[0] // 2
        part = self.stack[:, self.next_row : stop]
        self.building[self.next_row : stop] = np.partition(part, k, axis=0)[k]
        self.next_row = stop
        if stop == self.stack.shape[1]:
            self.median_small, self.full, self.stack = self.building, None, None

    # Downsampled animal mask, grown by a safety margin, marking pixels kept out of the background.
    def _hide_mask(self, animal):
        hide = _shrink(animal * 255, self.scale) > 0
        return cv2.dilate(hide.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0

    # Remove an animal the median has absorbed: inpaint it from the surrounding floor in the
    # median and in every stored sample, and drop the pending median that still contains it.
    def repair(self, animal):
        if self.median_small is None or not animal.any():
            return
        hide = self._hide_mask(animal)
        if hide.shape != self.median_small.shape:
            return
        self.median_small = cv2.inpaint(
            self.median_small, hide.astype(np.uint8), 3, cv2.INPAINT_TELEA
        )
        for sample in self.samples:
            sample[hide] = self.median_small[hide]
        self.full = None
        self.stack = None

    # True once the median of `n_frames` samples has been fully computed and published.
    def complete(self, n_frames):
        return (
            self.median_small is not None
            and self.stack is None
            and len(self.samples) >= max(int(n_frames), 1)
        )

    # Every `interval` frames store a downsampled frame, animal pixels replaced by background;
    # the new median is spread over the following frames to avoid a per-sample time spike.
    def update(self, sub, background, animal, n_frames, interval):
        interval = max(int(interval), 1)
        self.n_seen += 1
        if (self.n_seen - 1) % interval:
            if self.stack is not None:
                self._advance_median(-(-self.stack.shape[1] // max(interval - 1, 1)))
            return
        small = _shrink(sub, self.scale)
        if animal is not None and animal.any():
            hide = self._hide_mask(animal)
            small[hide] = _shrink(background, self.scale)[hide]
        self.samples.append(small)
        while len(self.samples) > max(int(n_frames), 1):
            self.samples.popleft()
        if len(self.samples) >= min(self.min_samples, int(n_frames)):
            self.stack = np.stack(self.samples)
            self.building = np.empty(small.shape, np.uint8)
            self.next_row = 0
            if self.median_small is None or interval == 1:
                self._advance_median(small.shape[0])


# Pipeline node segmenting the animal against a median background into head pose rows.
class AxolotlTrackingMethod(ImageToDataNode):
    # Register the node name, monitored headers and diagnostic image options.
    def __init__(self, *args, **kwargs):
        super().__init__(*args, name="axolotl_tracking", **kwargs)
        self.monitored_headers = ["biggest_area", "f0_theta"]
        self.diagnostic_image_options = [
            "background", "fixed_background", "difference", "axolotl detection",
            "intensity threshold",
        ]
        self.fishes = None
        self.background = MedianBackground()
        self.fixed_background = MedianBackground()
        self.last_animal = None

    # Reset the tracker when segment or fish-count params change, or on reset flag.
    def changed(self, vals):
        if any(p in vals.keys() for p in ["n_segments", "n_fish_max"]) or vals.get(
            "reset", False
        ):
            self.reset()

    # Rebuild the output columns and the Fishes tracker from current params.
    def reset(self):
        self._output_type = namedtuple(
            "t",
            list(
                chain.from_iterable(
                    [
                        _fish_column_names(i_fish, self._params.n_segments - 1)
                        for i_fish in range(self._params.n_fish_max)
                    ]
                )
            )
            + ["biggest_area", "body_x", "body_y", "body_length"],
        )
        self._output_type_changed = True
        self.fishes = Fishes(
            self._params.n_fish_max,
            n_segments=self._params.n_segments - 1,
            pos_std=self._params.pos_uncertainty,
            pred_coef=self._params.prediction_uncertainty,
            angle_std=np.pi / 10,
            persist_fish_for=self._params.persist_fish_for,
        )
        self.background.reset()
        self.fixed_background.reset()
        self.last_animal = None

    # Accept connected components of `mask` that look like an axolotl, largest first.
    # Returns (pose rows, animal mask, (body x, body y, centerline length), biggest area, messages).
    def _find_animals(
        self, mask, x0, y0, frame_shape, n_fish_max, n_segments, fish_area,
        border_margin, min_elongation, min_fill,
    ):
        animal = np.zeros(mask.shape, np.uint8)
        _, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
        stats[1:, cv2.CC_STAT_LEFT] += x0
        stats[1:, cv2.CC_STAT_TOP] += y0
        max_area = float(np.max(stats[1:, cv2.CC_STAT_AREA])) if len(stats) > 1 else 0.0
        found, messages, body = [], [], (np.nan, np.nan, np.nan)
        for i_comp in np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1] + 1:
            if len(found) >= n_fish_max:
                break
            area = stats[i_comp, cv2.CC_STAT_AREA]
            if not fish_area[0] < area < fish_area[1]:
                continue

            left = stats[i_comp, cv2.CC_STAT_LEFT]
            top = stats[i_comp, cv2.CC_STAT_TOP]
            width = stats[i_comp, cv2.CC_STAT_WIDTH]
            height = stats[i_comp, cv2.CC_STAT_HEIGHT]
            if (
                left < border_margin
                or top < border_margin
                or left + width > frame_shape[1] - border_margin
                or top + height > frame_shape[0] - border_margin
            ):
                messages.append("W:An object of right area found outside margins")
                continue

            component = (
                labels[top - y0 : top - y0 + height, left - x0 : left - x0 + width]
                == i_comp
            ).astype(np.uint8)
            ys, xs = np.nonzero(component)
            eigenvalues = np.sort(
                np.linalg.eigvalsh(np.cov(np.stack([xs, ys]).astype(float)))
            )
            elongation = np.sqrt(eigenvalues[1] / max(eigenvalues[0], 1e-6))
            fill = area / float(width * height)
            if elongation < min_elongation or fill < min_fill:
                messages.append("W:Object of right area rejected by shape")
                continue

            points = axolotl_centerline(component, n_segments + 1)
            if points is None:
                messages.append("W:No centerline found")
                continue
            points = points + np.array([left, top])

            angles = np.mod(points_to_angles(points) + np.pi, np.pi * 2) - np.pi
            angles[1:] = np.unwrap(angles[1:] - angles[0])
            found.append(np.concatenate([points[0], angles]))

            animal[top - y0 : top - y0 + height, left - x0 : left - x0 + width] |= component
            if len(found) == 1:
                length = float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)))
                body = (centroids[i_comp, 0] + x0, centroids[i_comp, 1] + y0, length)
        return found, animal, body, max_area, messages

    # Per frame: subtract inverted background, filter components, fit centerlines, track.
    def _process(
        self,
        image,
        n_fish_max: Param(1, (1, 50)),
        n_segments: Param(10, (2, 30)),
        invert: Param(True, desc="Animal darker than background (white projector)"),
        fix_background: Param(
            True,
            desc="Track against a background built once after launch/reset from bg_n_frames "
            "samples every bg_interval frames, then frozen; off = dynamic background "
            "with fallback",
        ),
        bg_threshold: Param(
            25,
            (1, 255),
            desc="Gray levels the animal is darker than the background",
        ),
        bg_n_frames: Param(30, (1, 300), desc="Frames in the median background"),
        bg_interval: Param(10, (1, 500), desc="Frames between background samples"),
        arena_x: Param(0.0, (0.0, 10000.0), desc="Arena centre x (synced from Arena ROI)"),
        arena_y: Param(0.0, (0.0, 10000.0), desc="Arena centre y (synced from Arena ROI)"),
        arena_r: Param(0.0, (0.0, 10000.0), desc="Arena radius, 0 = whole frame"),
        arena_margin: Param(
            15, (0, 300), desc="Pixels excluded inside the arena edge (dark wall)"
        ),
        fallback: Param(
            "absolute",
            ["off", "absolute", "quantile"],
            desc="One-frame intensity threshold used when the background finds no animal",
            gui=False,
        ),
        fallback_bg_threshold: Param(
            30, (0, 255), desc="absolute fallback: gray level at or below which pixels are animal"
        ),
        fallback_quantile: Param(
            0.995,
            (0.5, 1.0, 0.0005),
            desc="quantile: animal = darkest (1 - q) fraction of arena pixels",
            gui=False,
        ),
        fish_area: Param((800, 20000), (1, 100000)),
        border_margin: Param(5, (0, 100)),
        min_elongation: Param(2.0, (1.0, 10.0)),
        min_fill: Param(0.05, (0.0, 1.0)),
        pos_uncertainty: Param(
            1.0,
            (0, 10.0),
            desc="Uncertainty in pixels about the location of the head center of mass",
        ),
        persist_fish_for: Param(
            2,
            (1, 50),
            desc="How many frames does the animal persist for if it is not detected",
        ),
        prediction_uncertainty: Param(0.1, (0.0, 10.0, 0.0001)),
        tail_length: Param(250.0, (1.0, 500.0)),
    ):
        if self.fishes is None:
            self.reset()
        else:
            self.fishes.predict()

        gray = image
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        if gray.dtype != np.uint8:
            gray = np.clip(gray, 0, 255).astype(np.uint8)

        sub, inside, x0, y0 = _arena_crop(gray, (arena_x, arena_y, arena_r), arena_margin)
        key = (x0, y0, sub.shape)
        fixed = self.fixed_background
        fixed_bg, fixed_ready = fixed.get(sub, inside, key)
        dynamic_bg, dynamic_ready = self.background.get(sub, inside, key)
        fixed_done = fixed.complete(bg_n_frames)
        if fix_background:
            bg, bg_ready = fixed_bg, fixed_ready
        else:
            bg, bg_ready = dynamic_bg, dynamic_ready
        diff = cv2.subtract(bg, sub) if invert else cv2.subtract(sub, bg)
        mask = ((diff > bg_threshold) & (inside > 0)).astype(np.uint8)
        shape_args = (
            x0, y0, gray.shape, n_fish_max, n_segments, fish_area,
            border_margin, min_elongation, min_fill,
        )
        found, animal, body, max_area, messages = self._find_animals(mask, *shape_args)

        # A still animal can be absorbed by the median; re-find it from this frame's intensity
        # alone and paint it out of the background so the median recovers.
        fallback_mask = None
        if not found and bg_ready and fallback != "off" and not fix_background:
            fallback_mask, level = intensity_mask(
                sub, inside, invert, fallback, fallback_bg_threshold, fallback_quantile
            )
            found_fb, animal_fb, body_fb, area_fb, messages_fb = self._find_animals(
                fallback_mask, *shape_args
            )
            if found_fb:
                found, animal, body, max_area = found_fb, animal_fb, body_fb, area_fb
                messages = messages_fb + [
                    "I:Animal re-detected by {} threshold {}".format(fallback, level)
                ]
                self.background.repair(animal)
                dynamic_bg, _ = self.background.get(sub, inside, key)
                bg = dynamic_bg

        for fish_coords in found:
            if self.fishes.update(fish_coords):
                messages.append("I:Updated previous fish")
            elif self.fishes.add_fish(fish_coords):
                messages.append("I:Added new fish")
            else:
                messages.append("E:More fish than n_fish max")

        if not found:
            messages.append(
                "W:No object of right area, between {:.0f} and {:.0f}".format(
                    *fish_area
                )
            )

        # Keep masking the last seen animal while it is lost, so the median never learns it.
        if animal.any():
            self.last_animal = animal
        elif self.last_animal is not None and self.last_animal.shape == animal.shape:
            animal = self.last_animal
        self.background.update(sub, dynamic_bg, animal, bg_n_frames, bg_interval)
        # The fixed background keeps sampling only until its first full median is published.
        if not fixed_done:
            fixed.update(sub, fixed_bg, animal, bg_n_frames, bg_interval)
            if fixed.complete(bg_n_frames):
                messages.append(
                    "I:Fixed background built from {} frames".format(len(fixed.samples))
                )
            elif fix_background:
                messages.append(
                    "I:Building fixed background {}/{}".format(
                        len(fixed.samples), int(bg_n_frames)
                    )
                )

        if self.set_diagnostic in self.diagnostic_image_options:
            full = np.zeros(gray.shape, np.uint8)
            region = (slice(y0, y0 + sub.shape[0]), slice(x0, x0 + sub.shape[1]))
            if self.set_diagnostic == "background":
                full[region] = dynamic_bg
            elif self.set_diagnostic == "fixed_background":
                full[region] = fixed_bg
            elif self.set_diagnostic == "difference":
                full[region] = diff
            elif self.set_diagnostic == "intensity threshold":
                if fallback_mask is None:
                    fallback_mask, _ = intensity_mask(
                        sub, inside, invert,
                        "absolute" if fallback == "absolute" else "quantile",
                        fallback_bg_threshold, fallback_quantile,
                    )
                full = gray.copy()
                full[region][fallback_mask > 0] = 255
            else:
                full = gray.copy()
                full[region][mask > 0] = 255
            self.diagnostic_image = full

        return NodeOutput(
            messages, self._output_type(*self.fishes.coords.flatten(), max_area, *body)
        )
