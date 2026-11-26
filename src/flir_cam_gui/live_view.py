"""Live image view: the frame, a draggable crosshair and the two line profiles.

Layout::

      +-----------------------------------+
      |  top: horizontal profile (row)    |
+-----+-----------------------------------+
|     |                                   |
|     |            image + crosshair      |  right: vertical
|     |                                   |  profile (column)
+-----+-----------------------------------+-------+

The crosshair stays interactive at all times, including while the camera is
streaming: dragging a line refreshes the profiles immediately and incoming
frames never move the crosshair.  The frames are rendered in the camera's own
orientation unless the user picks a display orientation, in which case the
frame (and therefore the profiles) is rotated/flipped for display.

Pixels are always square: a frame is drawn with the sensor's own aspect ratio,
whatever the window shape, the sensor geometry or the display orientation, so
switching camera, rotating, flipping or transposing can never stretch it.
"""

from __future__ import annotations

import time
from typing import Optional, Tuple

import numpy as np
import pyqtgraph as pg
from PyQt6 import QtCore, QtGui
from PyQt6.QtCore import Qt, QTimer, pyqtSignal

PALETTES = ("grayscale", "viridis", "inferno", "plasma", "turbo", "magma", "hot")

# Display orientations. "as acquired" shows the frame exactly as the camera
# delivered it (row 0 at the top); the others transform the displayed frame,
# e.g. for a camera that is physically mounted rotated on the bench.
ORIENTATIONS = (
    "as acquired",
    "rotate 90° CW",
    "rotate 90° CCW",
    "rotate 180°",
    "flip horizontal",
    "flip vertical",
    "transpose",
)
DEFAULT_ORIENTATION = ORIENTATIONS[0]

_ROT90 = {"rotate 90° CW": -1, "rotate 90° CCW": 1}

#: maximum number of points drawn per profile (frames can be 20+ MP)
_MAX_PROFILE_POINTS = 1200
#: how often auto levels may be recomputed while streaming
_LEVELS_INTERVAL_S = 0.4
#: coalescing interval for crosshair-follows-mouse updates
_HOVER_INTERVAL_MS = 15
#: how close (screen px) a press must be to a line to grab it
_GRAB_PIXELS = 8
#: fixed axis sizes (device independent px) that keep the plots aligned
_AXIS_W = 58
#: height of a horizontal axis: the tick labels *and* the axis title, with a
#: little air above and below them (a smaller band makes the two overlap)
_AXIS_H = 48
#: gap (px) between an axis line and its tick labels
_AXIS_TICK_OFFSET = 6
#: band of the profile's intensity axis: just the downward ticks (its values
#: stand on the line, inside the empty cell above the profile)
_RULER_AXIS_H = 12
#: length of those ticks, pointing down from the axis line
_TICK_LEN = 5
#: width of the band that carries the vertical profile's axis title
_TITLE_W = 24


def apply_orientation(arr: np.ndarray, name: str) -> np.ndarray:
    """Return *arr* as it should be displayed for the given orientation name."""
    if name in _ROT90:
        return np.rot90(arr, k=_ROT90[name])
    if name == "rotate 180°":
        return arr[::-1, ::-1]
    if name == "flip horizontal":
        return arr[:, ::-1]
    if name == "flip vertical":
        return arr[::-1, :]
    if name == "transpose":
        # Mirror about the main diagonal: swaps rows and columns (and keeps a
        # trailing colour axis where it is).
        return np.swapaxes(arr, 0, 1)
    return arr


class _UprightTickAxis(pg.AxisItem):
    """Bottom axis whose tick values stand upright (rotated 90°) on the line.

    pyqtgraph 0.14 has no ``tickTextRotate`` style, so the axis line, the
    downward ticks and the grid come from :class:`~pyqtgraph.AxisItem` (with its
    own values turned off) and the values are painted here, reading
    bottom-to-top.  Upright, a value needs a few pixels of width instead of a
    whole number, so every tick of a narrow profile stays legible.

    The values sit above the line -- outside this item's own box -- so
    :meth:`boundingRect` reserves that space for them.
    """

    def __init__(self):
        super().__init__("bottom")
        self.setStyle(showValues=False)
        self._space = None

    def _label_space(self) -> float:
        """Room (px) the upright values need above the axis line."""
        if self._space is None:
            width = self.mapRectFromParent(self.geometry()).width()
            metrics = QtGui.QFontMetricsF(self.style["tickFont"] or self.font())
            longest = max((metrics.horizontalAdvance(text)
                           for _value, text in self._tick_labels(width)), default=0.0)
            self._space = (longest + 1.0 + float(self.style["tickTextOffset"][1])
                           if longest else 0.0)
        return self._space

    def _tick_labels(self, width: float) -> list[tuple[float, str]]:
        """``(value, text)`` for the major ticks only.

        The minor levels have to be skipped: their strings are not always
        empty, and drawn upright they would land between the values.
        """
        lo, hi = self.range
        if hi <= lo or width <= 0:      # not laid out yet, or nothing to show
            return []
        levels = self.tickValues(lo, hi, width)
        if not levels:
            return []
        spacing, values = levels[0]
        strings = self.tickStrings(
            values, self.autoSIPrefixScale * self.scale, spacing)
        return [(value, text) for value, text in zip(values, strings) if text]

    def boundingRect(self):
        rect = super().boundingRect()
        rect.setTop(rect.top() - self._label_space())
        return rect

    def setRange(self, mn, mx):
        super().setRange(mn, mx)
        self._space = None          # the values change with the axis range
        self.prepareGeometryChange()

    def resizeEvent(self, ev=None):
        super().resizeEvent(ev)
        self._space = None

    def paint(self, p, opt, widget):
        super().paint(p, opt, widget)   # axis line, ticks and grid
        lo, hi = self.range
        bounds = self.mapRectFromParent(self.geometry())
        width = bounds.width()
        if hi <= lo or width <= 0:
            return
        font = self.style["tickFont"] or self.font()
        metrics = QtGui.QFontMetricsF(font)
        # A value is painted bottom-to-top, so `end` is where its lowest glyph
        # starts: just above the axis line.
        end = bounds.top() - float(self.style["tickTextOffset"][1])
        thickness = metrics.height()
        p.save()
        p.setFont(font)
        p.setPen(self.textPen())
        p.setClipRect(self.boundingRect().toAlignedRect())
        for value, text in self._tick_labels(width):
            x = (value - lo) * width / float(hi - lo)
            if x < 0.0 or x > width:
                continue
            length = metrics.horizontalAdvance(text) + 1.0
            p.save()
            p.translate(x, end)
            p.rotate(-90)  # reads bottom-to-top
            p.drawText(
                QtCore.QRectF(0.0, -thickness / 2.0, length, thickness),
                int(QtCore.Qt.AlignmentFlag.AlignLeft
                    | QtCore.Qt.AlignmentFlag.AlignVCenter),
                text)
            p.restore()
        p.restore()


class _HoverImage(pg.ImageItem):
    """ImageItem that reports hover positions for crosshair following."""

    def __init__(self, owner):
        super().__init__()
        self._owner = owner

    def hoverEvent(self, ev):
        if ev.isExit():
            return
        try:
            pos = self.mapSceneToView(ev.scenePos())
        except Exception:
            pos = None
        if pos is not None:
            self._owner._hover_value(pos)


class LiveViewWidget(pg.GraphicsLayoutWidget):
    """Central live image with crosshair + line profiles."""

    crosshairMoved = pyqtSignal(int, int, float)  # x, y, value at intersection

    def __init__(self, parent=None):
        super().__init__(parent)
        self._src: Optional[np.ndarray] = None          # frame as acquired
        self._arr: Optional[np.ndarray] = None          # frame as displayed
        self._last_meta: Optional[dict] = None
        self._shape: Optional[Tuple[int, int]] = None
        self._follow_mouse = True
        self._bit_depth = 16
        self._auto_levels = True
        #: display-only contrast.  In manual mode the levels are exactly what
        #: the user set; in auto mode they are computed from each frame using
        #: the 0.5th percentile as black and _auto_max_pct as white, so the
        #: user controls how much of the histogram auto contrast clips.
        self._auto_max_pct = 99.5
        self._manual_levels: Optional[Tuple[float, float]] = None
        self._orientation = DEFAULT_ORIENTATION
        self._dragging = False
        self._drag_line: Optional[pg.InfiniteLine] = None
        self._levels_at = 0.0
        self._hover_pos: Optional[Tuple[float, float]] = None

        # --- image plot -----------------------------------------------------
        self.img = _HoverImage(self)
        self.img.setAutoDownsample(True)  # cheap rendering of large frames
        # Needed for "crosshair follows mouse"; ImageItem disables it by default.
        self.img.setAcceptHoverEvents(True)
        self.image_plot = self.addPlot(row=1, col=1)
        self.image_plot.addItem(self.img)
        self.image_plot.setMenuEnabled(False)
        self.image_plot.hideButtons()
        self.image_plot.setLabel("bottom", "Pixel X")
        self.image_plot.setLabel("left", "Pixel Y")
        # Fixed axis sizes keep the three plot areas exactly aligned, so the
        # linked profile plots line up with the image pixels.
        self.image_plot.getAxis("left").setWidth(_AXIS_W)
        image_bottom = self.image_plot.getAxis("bottom")
        image_bottom.setHeight(_AXIS_H)
        image_bottom.setStyle(tickTextOffset=_AXIS_TICK_OFFSET)
        # Row 0 of the array is drawn at the top of the plot.
        self.image_plot.invertY(True)
        self.image_plot.getViewBox().disableAutoRange()
        # A pixel must stay square on screen.  Without this (pyqtgraph leaves
        # the axes independent by default) the frame is stretched to fill the
        # plot area, so any sensor whose aspect differs from the window -- or
        # the same sensor after a rotation/transpose -- comes out distorted.
        # ratio 1 == x and y keep the same scale, whatever the sensor gives us.
        self.image_plot.getViewBox().setAspectLocked(True, 1.0)
        self._v_line = self._add_crosshair_line(
            pos=0, angle=90, pen=pg.mkPen("#30d0ff", width=1))
        self._h_line = self._add_crosshair_line(
            pos=0, angle=0, pen=pg.mkPen("#ffd166", width=1))
        self.hud_text = pg.TextItem(anchor=(0, 0), color="#8ff")
        self.image_plot.addItem(self.hud_text, ignoreBounds=True)
        self.hud_text.setPos(0, 0)

        # --- horizontal profile (top) ---------------------------------------
        # x = pixel X (linked to the image), y = intensity (auto-ranged).
        self.top = self.addPlot(row=0, col=1)
        self.top.setMenuEnabled(False)
        self.top.hideButtons()
        self.top.setXLink(self.image_plot)
        self.top.setMouseEnabled(x=True, y=False)
        self.top.getViewBox().enableAutoRange(axis="y")
        self.top.getAxis("left").setWidth(_AXIS_W)
        self.top.hideAxis("bottom")  # the image plot already labels Pixel X
        self._top_curve = self.top.plot([], pen=pg.mkPen("#00e676", width=2))
        self.top.setLabel("left", "Intensity (row)")
        self.top.showGrid(x=True, y=True, alpha=0.3)

        # --- vertical profile (right) ---------------------------------------
        # x = intensity (auto-ranged), y = pixel Y (linked to the image, so it
        # shares the image's inverted axis: row 0 at the top).
        self.right = self.addPlot(row=1, col=2)
        self.right.setMenuEnabled(False)
        self.right.hideButtons()
        self.right.invertY(True)
        self.right.setYLink(self.image_plot)
        self.right.setMouseEnabled(x=False, y=True)
        self.right.getViewBox().enableAutoRange(axis="x")
        self.right.hideAxis("left")  # the image plot already labels Pixel Y
        self.right.hideAxis("top")
        # The bottom axis stays as a blank band of exactly the image's Pixel X
        # height: both view boxes then start and end at the same y, so the
        # profile keeps lining up with the image rows.  Its intensity values
        # are painted by the ruler above (see below).
        profile_bottom = self.right.getAxis("bottom")
        profile_bottom.setHeight(_AXIS_H)
        profile_bottom.setStyle(showValues=False)
        self._right_curve = self.right.plot([], pen=pg.mkPen("#e879f9", width=2))
        # Vertical title on the outer edge, like the image's Pixel Y.  The
        # right axis carries the title only: its values are pixel rows, which
        # the image already labels.
        profile_right = self.right.getAxis("right")
        profile_right.setStyle(showValues=False)
        profile_right.setWidth(_TITLE_W)
        self.right.setLabel("right", "Intensity (col)")
        self.right.showGrid(x=True, y=True, alpha=0.3)

        # --- intensity ruler above the profile -------------------------------
        # The empty cell above the profile column carries the intensity scale,
        # with its values turned upright: the column is far too narrow for a
        # row of "0.2 0.4 ...", which is what used to run into the axis title.
        # It is a separate plot so the values can sit above the profile without
        # shortening the profile's view box; its x range is linked to the
        # profile's, and both plots reserve the same side band, so the values
        # line up with the curve below.
        self.intensity_ruler = self.addPlot(row=0, col=2)
        ruler = self.intensity_ruler
        ruler.setMenuEnabled(False)
        ruler.hideButtons()
        for side in ("left", "top"):
            ruler.hideAxis(side)
        # Margin instead of a side axis, so the ruler's plotting area is exactly
        # as wide as the profile's and a value sits over the column it belongs
        # to.
        ruler.layout.setContentsMargins(1, 1, 1 + _TITLE_W, 1)
        ruler.setMouseEnabled(x=False, y=False)
        intensity_axis = _UprightTickAxis()
        intensity_axis.setHeight(_RULER_AXIS_H)
        intensity_axis.setStyle(tickTextOffset=_AXIS_TICK_OFFSET,
                                tickLength=_TICK_LEN)  # positive: points down
        # The values are drawn above the line, over the ruler's empty view box,
        # so the axis has to paint on top of it.
        intensity_axis.setZValue(5)
        ruler.setAxisItems({"bottom": intensity_axis})
        ruler.setXLink(self.right)

        self.ci.layout.setRowStretchFactor(0, 1)
        self.ci.layout.setRowStretchFactor(1, 6)
        self.ci.layout.setColumnStretchFactor(1, 6)
        self.ci.layout.setColumnStretchFactor(2, 1)

        # --- optional intensity histogram -------------------------------------
        # Created lazily on the first show(); the user toggles it with the
        # "Show histogram" checkbox.  It mirrors the image item's palette and
        # levels, and can be moved to re-level the image by hand.
        self._hist = pg.HistogramLUTItem()
        self._hist_added = False
        self._hist_visible = False

        # --- coalescing timers ----------------------------------------------
        self._hover_timer = QTimer(self)
        self._hover_timer.setSingleShot(True)
        self._hover_timer.setInterval(_HOVER_INTERVAL_MS)
        self._hover_timer.timeout.connect(self._apply_hover)

        self._hud_base = ""
        self.clear = self.clear_frame

    def _add_crosshair_line(self, *, pos, angle, pen) -> pg.InfiniteLine:
        """Add a crosshair line the user can grab and drag at any time."""
        line = pg.InfiniteLine(pos=pos, angle=angle, movable=True, pen=pen)
        self.image_plot.addItem(line)
        line.sigPositionChanged.connect(self._on_crosshair_moved)
        return line

    # -- properties -----------------------------------------------------------
    @property
    def orientation(self) -> str:
        return self._orientation

    @property
    def bit_depth(self) -> int:
        return self._bit_depth

    @property
    def auto_levels(self) -> bool:
        return self._auto_levels

    @property
    def displayed_size(self) -> Optional[Tuple[int, int]]:
        """(width, height) of the image currently on screen, or None."""
        if self._arr is None:
            return None
        return int(self._arr.shape[1]), int(self._arr.shape[0])

    @property
    def aspect_locked(self) -> bool:
        """True while the view keeps pixels square (the image never stretches)."""
        return self.image_plot.getViewBox().state["aspectLocked"] is not False

    # -- incoming frames -----------------------------------------------------
    def show_frame(self, arr: np.ndarray, meta: Optional[dict] = None) -> None:
        """Display *arr* (height, width[, channels]) and refresh the profiles."""
        if arr is None:
            return
        arr = np.asarray(arr)
        self._src = arr
        self._last_meta = meta

        disp = apply_orientation(arr, self._orientation)
        if not disp.flags.c_contiguous:
            disp = np.ascontiguousarray(disp)
        self._arr = disp

        h, w = disp.shape[0], disp.shape[1]
        self.img.setImage(disp, autoLevels=False, axisOrder="row-major")

        if self._auto_levels and (time.monotonic() - self._levels_at) >= _LEVELS_INTERVAL_S:
            self._apply_levels()
        if self.img.levels is None:
            # pyqtgraph raises inside paint() -- and therefore draws nothing --
            # when a downsampled image is painted with no levels at all.  A
            # frame must never be left unlevelled, whatever the Levels control
            # is set to: running with 'auto' off and no frame yet is exactly
            # that case.
            self._apply_levels()
        if self._shape != (h, w):
            # First frame, or the frame geometry changed (ROI/binning change):
            # fit the new extent once; user zoom/pan is preserved in between.
            self._shape = (h, w)
            self._fit(h, w)
        self._update_profiles()

    def _fit(self, h: int, w: int) -> None:
        """Fit the whole image extent -- an explicit range, never autoRange.

        With the aspect lock on, the requested extent is kept fully visible and
        the shorter axis of the plot area is padded instead, so the frame is
        centred with square pixels rather than stretched to fill the viewport.
        """
        vb = self.image_plot.getViewBox()
        vb.disableAutoRange()
        vb.setRange(xRange=(0, w), yRange=(0, h), padding=0.0)
        # Keep the crosshair on the frame: with square pixels the plot area can
        # be larger than the image, and a line parked in that empty margin would
        # sit on a profile that is not a real row/column.  Signals stay blocked
        # here -- show_frame refreshes the profiles right after this call.
        for line, upper in ((self._v_line, w), (self._h_line, h)):
            line.blockSignals(True)
            try:
                line.setBounds((0, upper))
                line.setValue(min(max(float(line.value()), 0.0), float(upper - 1)))
            finally:
                line.blockSignals(False)

    def _apply_levels(self) -> None:
        a = self._arr
        if a is None:
            return
        if self._auto_levels and a.size:
            step = max(1, a.size // 200_000)
            sub = a.ravel()[::step]
            # White point: the user-selected upper percentile (99.5 % by
            # default).  Black point stays at the 0.5th percentile.
            hi_pct = min(100.0, max(50.0, float(self._auto_max_pct)))
            try:
                lo, hi = (float(v) for v in np.percentile(sub, (0.5, hi_pct)))
            except Exception:
                lo, hi = float(sub.min()), float(sub.max())
            lo, hi = self._clamp_levels(lo, hi)
            self.img.setLevels([lo, hi])
        else:
            lo, hi = self._manual_levels or (0.0, float(2 ** self._bit_depth - 1))
            lo, hi = self._clamp_levels(lo, hi)
            self.img.setLevels([lo, hi])
        self._levels_at = time.monotonic()

    def _clamp_levels(self, lo: float, hi: float) -> Tuple[float, float]:
        """Keep display levels inside the selected bit depth and non-empty."""
        top = float(2 ** self._bit_depth - 1)
        lo = min(max(float(lo), 0.0), top)
        hi = min(max(float(hi), 0.0), top)
        if hi <= lo:
            if lo < top:
                hi = lo + 1.0
            else:
                lo, hi = max(0.0, top - 1.0), top
        return lo, hi

    # -- crosshair -----------------------------------------------------------
    def _on_crosshair_moved(self, _line=None) -> None:
        self._update_profiles(user_moved=True)

    def _hover_value(self, scene_point) -> None:
        if scene_point is None or self._arr is None:
            return
        if not self._follow_mouse or self._dragging:
            return
        h, w = self._arr.shape[0], self._arr.shape[1]
        x = min(max(float(scene_point.x()), 0.0), w - 1)
        y = min(max(float(scene_point.y()), 0.0), h - 1)
        self._hover_pos = (x, y)
        if not self._hover_timer.isActive():
            self._hover_timer.start()

    def _apply_hover(self) -> None:
        if self._hover_pos is None or self._dragging or not self._follow_mouse:
            return
        x, y = self._hover_pos
        # Moving the lines triggers _on_crosshair_moved -> profile refresh.
        self._v_line.setValue(x)
        self._h_line.setValue(y)
        self._hover_pos = None

    # -- crosshair dragging ---------------------------------------------------
    #
    # The drag is handled here, at the view level, instead of by the lines
    # themselves: pyqtgraph only forwards a single start/finish drag event to a
    # movable item (the mouse moves in between never reach it), so a line
    # grabbed that way jumps once and then stops following the cursor -- exactly
    # the "cannot move the crosshair" behaviour.  Handling the press/move/release
    # ourselves keeps the crosshair glued to the cursor, mid-acquisition
    # included, and leaves pan/zoom alone when the press misses both lines.

    def _view_pos(self, widget_pos) -> Optional[Tuple[float, float]]:
        """Viewport coordinates -> image pixel coordinates (None if unmappable)."""
        vb = self.image_plot.getViewBox()
        # mapToScene() takes a QPoint (it rejects a QPointF outright).
        point = widget_pos.toPoint() if hasattr(widget_pos, "toPoint") else widget_pos
        try:
            view = vb.mapSceneToView(self.mapToScene(point))
        except Exception:
            return None
        return float(view.x()), float(view.y())

    def _line_near(self, widget_pos) -> Optional[pg.InfiniteLine]:
        """The crosshair line within _GRAB_PIXELS of *widget_pos* (or None)."""
        pos = self._view_pos(widget_pos)
        if pos is None:
            return None
        px, py = self.image_plot.getViewBox().viewPixelSize()
        candidates = ((self._v_line, abs(pos[0] - self._v_line.value()) / (px or 1.0)),
                      (self._h_line, abs(pos[1] - self._h_line.value()) / (py or 1.0)))
        line, distance = min(candidates, key=lambda c: c[1])
        return line if distance <= _GRAB_PIXELS else None

    def _drag_to(self, widget_pos) -> None:
        """Move the grabbed line to the cursor, staying on the frame."""
        line = self._drag_line
        pos = self._view_pos(widget_pos)
        if line is None or pos is None or self._arr is None:
            return
        h, w = self._arr.shape[0], self._arr.shape[1]
        # setValue() refreshes the profiles through _on_crosshair_moved().
        if line is self._v_line:
            line.setValue(min(max(pos[0], 0.0), float(w - 1)))
        else:
            line.setValue(min(max(pos[1], 0.0), float(h - 1)))

    def mousePressEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton:
            line = self._line_near(ev.position())
            if line is not None:
                self._drag_line = line
                self._dragging = True
                self._hover_pos = None
                self.viewport().setCursor(Qt.CursorShape.SizeHorCursor
                                          if line is self._v_line
                                          else Qt.CursorShape.SizeVerCursor)
                ev.accept()
                return
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        if self._drag_line is not None and ev.buttons() & Qt.MouseButton.LeftButton:
            self._drag_to(ev.position())
            ev.accept()
            return
        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev):
        if self._drag_line is not None:
            self._drag_to(ev.position())
            self._drag_line = None
            self._dragging = False
            self.viewport().unsetCursor()
            ev.accept()
            return
        super().mouseReleaseEvent(ev)

    def _update_profiles(self, user_moved: bool = False) -> None:
        """Redraw both line profiles for the current crosshair position."""
        a = self._arr
        if a is None:
            return
        h, w = a.shape[0], a.shape[1]
        x = int(round(min(max(self._v_line.value(), 0), w - 1)))
        y = int(round(min(max(self._h_line.value(), 0), h - 1)))

        if a.ndim == 3:
            row = np.asarray(a[y, :, :], dtype=np.float64).mean(axis=1)
            col = np.asarray(a[:, x, :], dtype=np.float64).mean(axis=1)
            value = float(np.asarray(a[y, x, :], dtype=np.float64).mean())
        else:
            row = np.asarray(a[y, :], dtype=np.float64)
            col = np.asarray(a[:, x], dtype=np.float64)
            value = float(a[y, x])

        step = max(1, -(-row.size // _MAX_PROFILE_POINTS))
        self._top_curve.setData(np.arange(0, row.size, step), row[::step])
        step_v = max(1, -(-col.size // _MAX_PROFILE_POINTS))
        self._right_curve.setData(col[::step_v], np.arange(0, col.size, step_v))

        self._set_hud(self._hud_suffix)
        self.crosshairMoved.emit(x, y, value)

    # -- display -------------------------------------------------------------
    @property
    def _hud_suffix(self) -> str:
        """Frame information shown after the caller-supplied HUD text."""
        if self._arr is None:
            return ""
        w, h = self.displayed_size
        m = self._last_meta or {}
        parts = [f"{w}x{h}"]
        if self._orientation != DEFAULT_ORIENTATION:
            parts.append(self._orientation)
        if m.get("pixel_format"):
            parts.append(str(m["pixel_format"]))
        if m.get("frame_id") is not None:
            parts.append(f"#{m['frame_id']}")
        return "  ".join(parts)

    def set_hud_text(self, text: str) -> None:
        self._hud_base = text
        self._set_hud(self._hud_suffix)

    def _set_hud(self, suffix: str) -> None:
        self.hud_text.setText(self._hud_base + ("  |  " + suffix if suffix else ""))

    def set_orientation(self, name: str) -> None:
        """Rotate/flip the displayed image (and its profiles)."""
        if name not in ORIENTATIONS:
            name = DEFAULT_ORIENTATION
        if name == self._orientation:
            return
        self._orientation = name
        if self._src is not None:
            self._shape = None
            self.show_frame(self._src, self._last_meta)

    def set_palette(self, name: str) -> None:
        cmap = None
        lookup = "gray" if name in ("", "grayscale", "gray") else name
        for source in (None, "matplotlib"):
            try:
                cmap = pg.colormap.get(lookup, source=source) if source else pg.colormap.get(lookup)
            except Exception:
                cmap = None
            if cmap is not None:
                break
        if cmap is not None:
            self.img.setLookupTable(cmap.getLookupTable(0.0, 1.0, 256))
            if self._hist_added:
                self._hist.gradient.setColorMap(cmap)
        else:
            self.img.setLookupTable(None)
        self.img.updateImage()

    def set_histogram_visible(self, visible: bool) -> None:
        """Show/hide the intensity histogram beside the live image."""
        self._hist_visible = bool(visible)
        if self._hist_visible and not self._hist_added:
            self.ci.addItem(self._hist, row=0, col=3, rowspan=2, colspan=1)
            self._hist.setImageItem(self.img)
            self._hist_added = True
            self.ci.layout.setColumnStretchFactor(3, 0)
        self._hist.setVisible(self._hist_visible)

    def set_bit_depth(self, bits: int, auto_levels: bool,
                      levels: Optional[tuple] = None,
                      auto_max_pct: Optional[float] = None) -> None:
        """Set the display contrast.

        *levels* is ``(min, max)`` for manual mode (``None`` keeps the current
        one, falling back to the full bit-depth range); *auto_max_pct* is the
        upper intensity percentile used as white by auto contrast.
        """
        self._bit_depth = int(bits)
        self._auto_levels = bool(auto_levels)
        if levels is not None:
            try:
                self._manual_levels = (float(levels[0]), float(levels[1]))
            except (TypeError, ValueError, IndexError):
                pass
        if auto_max_pct is not None:
            self._auto_max_pct = float(auto_max_pct)
        self._apply_levels()

    def set_follow_mouse(self, follow: bool) -> None:
        self._follow_mouse = bool(follow)

    # -- lifecycle -----------------------------------------------------------
    def clear_frame(self) -> None:
        """Forget the current frame (used when the camera disconnects)."""
        self._src = None
        self._arr = None
        self._last_meta = None
        self._shape = None
        self.img.clear()
        self._top_curve.setData([], [])
        self._right_curve.setData([], [])
        self._set_hud("")

    # NOTE: GraphicsLayoutWidget.__init__ binds `self.clear` to
    # GraphicsLayout.clear, which *removes every plot from the layout*.  Rebind
    # it: callers that clear the view mean "drop the frame", not "destroy the
    # widget".  Use `self.ci.clear()` if the layout itself must be emptied.
    clear = clear_frame
    _clear_frame = clear_frame

    def reset_view(self) -> None:
        """Fit the image to the viewport (instant: sets an explicit range)."""
        if self._arr is None:
            self.image_plot.getViewBox().disableAutoRange()
            return
        h, w = self._arr.shape[0], self._arr.shape[1]
        self._fit(h, w)
