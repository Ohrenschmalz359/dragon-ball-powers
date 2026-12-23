"""Invisibility: hand on the forehead = disappear, same gesture again = reappear.

The person is not cut out of the picture: while invisible, the live image is replaced by
a photo of the empty room (key B). That leaves no outline, but the room is a still image.
Tracking keeps running on the real camera image, so the gesture still works.
"""

from __future__ import annotations

import math

import numpy as np

from dragon_ball_powers.datatypes import HandLandmark, PoseLandmark, TrackingFrame
from dragon_ball_powers.primitives import SceneInput

HOLD_TIME = 0.5        # s the hand must stay on the forehead
RELEASE_TIME = 0.4     # s the hand must be away before the gesture can trigger again
DROPOUT_TIME = 0.2     # s of lost detection that does not restart the hold
COUNTDOWN = 5.0        # s to leave the picture after pressing B
FADE_TIME = 0.7        # s of the disappear / reappear transition
_FIRST_ID = 1 << 40    # image ids that never collide with camera frame ids

_HAND_POINTS = (
    HandLandmark.INDEX_MCP, HandLandmark.MIDDLE_MCP, HandLandmark.RING_MCP,
    HandLandmark.INDEX_PIP, HandLandmark.MIDDLE_PIP, HandLandmark.RING_PIP,
    HandLandmark.INDEX_TIP, HandLandmark.MIDDLE_TIP, HandLandmark.RING_TIP,
)


def hand_on_forehead(tf: TrackingFrame | None) -> bool:
    """True if a hand covers the forehead of the tracked person."""
    pose = tf.pose if tf is not None else None
    if pose is None:
        return False
    face = (PoseLandmark.NOSE, PoseLandmark.LEFT_EYE, PoseLandmark.RIGHT_EYE)
    if not all(pose.visible(i, 0.3) for i in face):
        return False
    pts = pose.landmarks[:, :2]
    eyes = (pts[PoseLandmark.LEFT_EYE] + pts[PoseLandmark.RIGHT_EYE]) / 2.0
    down = pts[PoseLandmark.NOSE] - eyes
    ears = float(np.linalg.norm(pts[PoseLandmark.LEFT_EAR] - pts[PoseLandmark.RIGHT_EAR]))
    eye_gap = float(np.linalg.norm(pts[PoseLandmark.LEFT_EYE] - pts[PoseLandmark.RIGHT_EYE]))
    width = max(ears, 2.2 * eye_gap)          # face width, robust to a turned head
    if width < 8.0:
        return False
    # "Up" follows the head tilt (from the nose through the eyes).
    length = float(np.linalg.norm(down))
    up = -down / length if length > 1e-3 else np.array((0.0, -1.0))
    side = np.array((-up[1], up[0]))
    forehead = eyes + up * 0.35 * width

    def inside(p: np.ndarray) -> bool:
        d = p - forehead
        return abs(float(d @ side)) < 0.6 * width and -0.25 * width < float(d @ up) < 0.45 * width

    for hand in tf.hands:
        if sum(inside(hand.landmarks[i, :2]) for i in _HAND_POINTS) >= 3:
            return True
    # The hand model often loses a hand that touches the face: fall back to the pose.
    for index, pinky in ((PoseLandmark.LEFT_INDEX, PoseLandmark.LEFT_PINKY),
                         (PoseLandmark.RIGHT_INDEX, PoseLandmark.RIGHT_PINKY)):
        if pose.visible(index) and pose.visible(pinky) and inside(pts[index]) and inside(pts[pinky]):
            return True
    return False


class Vanish:
    def __init__(self) -> None:
        self.hidden = False
        self.background: np.ndarray | None = None
        self._key: object = None              # camera setup the background belongs to
        self._capture_at: float | None = None
        self._announced = 0
        self._samples: list[np.ndarray] = []
        self._last_sample_id = -1
        self._hold_since: float | None = None
        self._last_seen = -math.inf
        self._armed = True
        self._fade = 0.0                      # 0 = visible .. 1 = invisible
        self._last_time: float | None = None
        self._next_id = _FIRST_ID
        self._plate_id = -1
        self.messages: list[tuple[str, str]] = []   # (text, level) for the app to show

    def _say(self, text: str, level: str = "info") -> None:
        self.messages.append((text, level))

    def _new_id(self) -> int:
        self._next_id += 1
        return self._next_id

    # ------------------------------------------------------------- controls

    def start_capture(self, now: float) -> None:
        """Take a new photo of the room after a countdown."""
        self.hidden = False
        self._fade = 0.0
        self._capture_at = now + COUNTDOWN
        self._announced = 0
        self._samples.clear()

    def toggle(self) -> None:
        if self.hidden:
            self.hidden = False
        elif self.background is None:
            self._say("Invisibility: press B, then leave the picture to photograph the room", "warning")
        else:
            self.hidden = True

    def update_gesture(self, tf: TrackingFrame | None, now: float) -> None:
        if hand_on_forehead(tf):
            self._last_seen = now
            if self._armed:
                if self._hold_since is None:
                    self._hold_since = now
                elif now - self._hold_since >= HOLD_TIME:
                    self._armed = False
                    self._hold_since = None
                    self.toggle()
        else:
            if now - self._last_seen > DROPOUT_TIME:
                self._hold_since = None
            if now - self._last_seen > RELEASE_TIME:
                self._armed = True

    # -------------------------------------------------------------- picture

    def _capture(self, scene: SceneInput, tf: TrackingFrame | None, now: float) -> None:
        if self._capture_at is None:
            return
        left = self._capture_at - now
        if left > 0:
            if math.ceil(left) != self._announced:
                self._announced = math.ceil(left)
                self._say(f"Leave the picture! Room photo in {self._announced}…")
            return
        if tf is not None and (tf.pose is not None or tf.hands):
            self._capture_at = None
            self._say("Someone is still in the picture: press B and try again", "warning")
            return
        if scene.image_id != self._last_sample_id:
            self._last_sample_id = scene.image_id
            self._samples.append(scene.image.copy())
        if len(self._samples) >= 15:
            # The median removes sensor noise.
            self.background = np.median(np.stack(self._samples), axis=0).astype(np.uint8)
            self._plate_id = self._new_id()
            self._samples.clear()
            self._capture_at = None
            self._say("Room saved: put a hand on your forehead to disappear")

    def compose(self, scene: SceneInput, tf: TrackingFrame | None, camera_key: object,
                now: float) -> SceneInput:
        """Return the picture to show for this tick."""
        dt = 0.0 if self._last_time is None else max(0.0, now - self._last_time)
        self._last_time = now
        image = scene.image
        if image is None:
            return scene
        key = (image.shape, camera_key)
        if key != self._key:                  # other camera / size / mirroring: photo is useless
            if self.background is not None:
                self._say("The camera changed: press B to photograph the room again", "warning")
            self.background = None
            self.hidden = False
            self._fade = 0.0
            self._samples.clear()
            self._key = key
        self._capture(scene, tf, now)
        if self.background is None:
            return scene
        step = min(dt, 0.1) / FADE_TIME
        self._fade = min(1.0, self._fade + step) if self.hidden else max(0.0, self._fade - step)
        if self._fade <= 0.0:
            return scene
        if self._fade >= 1.0:
            return SceneInput(self.background, self._plate_id, scene.scene_size, scene.time)
        return SceneInput(self._transition(image, now), self._new_id(), scene.scene_size, scene.time)

    def _transition(self, image: np.ndarray, now: float) -> np.ndarray:
        """Cross-fade with a "teleport" shimmer: only what differs from the photo shimmers."""
        a = self._fade
        strength = math.sin(math.pi * a)
        live = image.astype(np.float32)
        plate = self.background.astype(np.float32)
        out = live + (plate - live) * a
        diff = np.abs(live - plate).max(axis=2) > 30
        rows = np.arange(image.shape[0])
        lines = (np.sin(rows * 0.35 - now * 25.0) > 0.4)[:, None] & diff
        out[lines] += np.array((110.0, 80.0, 30.0), np.float32) * strength   # BGR, blue glow
        return np.clip(out, 0, 255).astype(np.uint8)
