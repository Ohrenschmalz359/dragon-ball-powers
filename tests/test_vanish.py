import numpy as np

from dragon_ball_powers.datatypes import HandObservation, PoseLandmark, PoseObservation, TrackingFrame
from dragon_ball_powers.primitives import SceneInput
from dragon_ball_powers.vanish import Vanish, hand_on_forehead


def frame(hand_y=None):
    pts = np.zeros((33, 3), np.float32)
    for index, xy in ((PoseLandmark.NOSE, (640, 300)), (PoseLandmark.LEFT_EYE, (665, 270)),
                      (PoseLandmark.RIGHT_EYE, (615, 270)), (PoseLandmark.LEFT_EAR, (710, 285)),
                      (PoseLandmark.RIGHT_EAR, (570, 285))):
        pts[index, :2] = xy
    visibility = np.zeros(33, np.float32)
    visibility[:11] = 1.0
    hands = []
    if hand_y is not None:
        hands = [HandObservation("left", np.tile(np.array((640, hand_y, 0), np.float32), (21, 1)))]
    return TrackingFrame(1, 0.0, 0.0, (1280, 720), None, hands, PoseObservation(pts, visibility))


def test_only_the_forehead_counts():
    assert hand_on_forehead(frame(220))
    assert not hand_on_forehead(frame(330))   # mouth
    assert not hand_on_forehead(frame(60))    # above the head
    assert not hand_on_forehead(frame())


def hold(v, tf, start, seconds):
    for i in range(int(seconds * 30)):
        v.update_gesture(tf, start + i / 30)


def test_gesture_toggles_once_per_touch():
    v = Vanish()
    v.background = np.zeros((2, 2, 3), np.uint8)
    hold(v, frame(220), 0.0, 3.0)
    assert v.hidden                            # holding on does not flicker back
    hold(v, frame(), 3.0, 1.0)
    hold(v, frame(220), 4.0, 1.0)
    assert not v.hidden


def test_capture_then_disappear():
    v = Vanish()
    room = np.full((72, 128, 3), 40, np.uint8)
    empty = TrackingFrame(1, 0.0, 0.0, (128, 72), None)
    v.start_capture(0.0)
    for i in range(20):
        v.compose(SceneInput(room, i, (128, 72)), empty, 0, 5.0 + i / 30)
    assert v.background is not None
    v.toggle()
    person = np.full((72, 128, 3), 200, np.uint8)
    for i in range(40):
        out = v.compose(SceneInput(person, 100 + i, (128, 72)), None, 0, 6.0 + i / 30)
    assert np.array_equal(out.image, room)


def test_no_photo_means_no_vanishing():
    v = Vanish()
    v.toggle()
    assert not v.hidden and v.messages
