import math
import os
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


HAND_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
THUMB_TIP = 4
INDEX_TIP = 8
WRIST = 0
MIDDLE_MCP = 9
PINCH_ON_RATIO = 0.38
PINCH_OFF_RATIO = 0.55
SHAPE_CLOSE_DISTANCE = 35
SHAPE_MIN_AREA_RATIO = 0.006
PREVIEW_WIDTH = 1280
PREVIEW_HEIGHT = 720
PREVIEW_X = 80
PREVIEW_Y = 40
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


def _model_path() -> Path:
    model_path = (
        Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        / "MachineLearning"
        / "hand_landmarker.task"
    )
    if model_path.is_file():
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = model_path.with_suffix(".task.download")
    try:
        with urllib.request.urlopen(HAND_LANDMARKER_MODEL_URL, timeout=30) as response:
            with temporary_path.open("wb") as model_file:
                shutil.copyfileobj(response, model_file)
        if temporary_path.stat().st_size == 0:
            raise RuntimeError("The downloaded hand landmarker model is empty.")
        temporary_path.replace(model_path)
    except (OSError, urllib.error.URLError) as exc:
        raise RuntimeError(
            "Could not download the MediaPipe hand landmarker model. "
            f"Check your internet connection and try again: {exc}"
        ) from exc
    finally:
        temporary_path.unlink(missing_ok=True)

    return model_path


def _open_camera(camera_index: int):
    backends = (
        (
            (cv2.CAP_DSHOW, "DirectShow"),
            (cv2.CAP_MSMF, "Media Foundation"),
            (cv2.CAP_ANY, "default"),
        )
        if os.name == "nt"
        else ((cv2.CAP_ANY, "default"),)
    )
    failures = []

    for backend, backend_name in backends:
        try:
            camera = cv2.VideoCapture(camera_index, backend)
        except cv2.error as exc:
            failures.append(f"{backend_name}: {exc}")
            continue

        if camera.isOpened():
            return camera

        camera.release()
        failures.append(f"{backend_name}: device did not open")

    details = "; ".join(failures)
    raise RuntimeError(
        f"Could not open webcam at index {camera_index}. Tried "
        f"{', '.join(name for _, name in backends)}. Check the camera index, "
        f"camera permissions, and whether another app is using the camera. "
        f"Details: {details}"
    )


def _draw_object(frame, center, shape_offsets, shape_label):
    contour = np.array(
        [
            (center[0] + offset_x, center[1] + offset_y)
            for offset_x, offset_y in shape_offsets
        ],
        dtype=np.int32,
    ).reshape((-1, 1, 2))
    cv2.fillPoly(frame, [contour], (40, 110, 220))
    cv2.polylines(frame, [contour], True, (255, 255, 255), 3)
    cv2.circle(frame, center, 4, (255, 255, 255), -1)
    max_height = max(abs(int(offset_y)) for _, offset_y in shape_offsets)
    label_position = (max(8, center[0] - 50), max(28, center[1] - max_height - 12))
    cv2.putText(
        frame,
        shape_label,
        label_position,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )


def _draw_hand(frame, landmarks, width, height):
    points = [
        (int(landmark.x * width), int(landmark.y * height))
        for landmark in landmarks
    ]
    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], (0, 255, 255), 2)
    for point in points:
        cv2.circle(frame, point, 4, (0, 180, 255), -1)


def _pinch_data(landmarks, width, height):
    thumb = landmarks[THUMB_TIP]
    index = landmarks[INDEX_TIP]
    wrist = landmarks[WRIST]
    middle_mcp = landmarks[MIDDLE_MCP]

    pinch_distance = math.hypot(
        (thumb.x - index.x) * width,
        (thumb.y - index.y) * height,
    )
    palm_size = max(
        math.hypot(
            (wrist.x - middle_mcp.x) * width,
            (wrist.y - middle_mcp.y) * height,
        ),
        1.0,
    )
    pinch_center = (
        int(((thumb.x + index.x) / 2) * width),
        int(((thumb.y + index.y) / 2) * height),
    )
    return pinch_distance / palm_size, pinch_center


def _is_index_only(landmarks, width, height):
    wrist = landmarks[WRIST]
    palm_size = math.hypot(
        (landmarks[0].x - landmarks[MIDDLE_MCP].x) * width,
        (landmarks[0].y - landmarks[MIDDLE_MCP].y) * height,
    )

    def is_extended(tip_index, joint_index):
        tip = landmarks[tip_index]
        joint = landmarks[joint_index]
        tip_distance = math.hypot(
            (tip.x - wrist.x) * width,
            (tip.y - wrist.y) * height,
        )
        joint_distance = math.hypot(
            (joint.x - wrist.x) * width,
            (joint.y - wrist.y) * height,
        )
        return tip_distance > joint_distance + palm_size * 0.08

    return is_extended(8, 6) and not any(
        is_extended(tip, joint)
        for tip, joint in ((12, 10), (16, 14), (20, 18))
    )


def _completed_shape(points, width, height):
    if len(points) < 4:
        return None

    contour = np.array(points, dtype=np.int32).reshape((-1, 1, 2))
    perimeter = cv2.arcLength(contour, True)
    if perimeter < 120:
        return None

    polygon = None
    for epsilon_ratio in (0.035, 0.05, 0.07):
        approximation = cv2.approxPolyDP(
            contour, perimeter * epsilon_ratio, True
        )
        if (
            3 <= len(approximation) <= 8
            and cv2.isContourConvex(approximation)
        ):
            polygon = approximation
            break
    if polygon is None:
        return None

    area = abs(cv2.contourArea(polygon))
    if area < width * height * SHAPE_MIN_AREA_RATIO:
        return None

    vertices = polygon.reshape((-1, 2))
    shape_label = _shape_label(vertices)
    moments = cv2.moments(polygon)
    center = (
        int(moments["m10"] / moments["m00"]),
        int(moments["m01"] / moments["m00"]),
    )
    offsets = vertices - np.array(center, dtype=np.int32)
    return center, offsets, shape_label


def _shape_label(vertices):
    corner_count = len(vertices)
    if corner_count == 3:
        return "Triangle"
    if corner_count == 4:
        sides = [
            math.hypot(
                float(vertices[(index + 1) % 4][0] - vertices[index][0]),
                float(vertices[(index + 1) % 4][1] - vertices[index][1]),
            )
            for index in range(4)
        ]
        right_angles = 0
        for index in range(4):
            previous = vertices[(index - 1) % 4] - vertices[index]
            following = vertices[(index + 1) % 4] - vertices[index]
            denominator = float(
                np.linalg.norm(previous) * np.linalg.norm(following)
            )
            if (
                denominator
                and abs(float(np.dot(previous, following))) / denominator < 0.35
            ):
                right_angles += 1
        if right_angles == 4 and min(sides) > 0 and max(sides) / min(sides) < 1.2:
            return "Square"
        return "Rectangle" if right_angles >= 3 else "Quadrilateral"
    if corner_count == 5:
        return "Pentagon"
    if corner_count == 6:
        return "Hexagon"
    return f"{corner_count}-sided polygon"


def create_virtual_object(camera_index: int = 0) -> None:
    """Create multiple hand-drawn shapes and move them with a pinch gesture."""
    vision = mp.tasks.vision
    model_path = _model_path()
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    camera = _open_camera(camera_index)

    objects = []
    pinch_was_active = False
    dragged_object = None
    drag_offset = (0, 0)
    index_path = []

    window_name = "Virtual Object Placement"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, PREVIEW_WIDTH, PREVIEW_HEIGHT)
    cv2.moveWindow(window_name, PREVIEW_X, PREVIEW_Y)

    try:
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            frame_timestamp_ms = 0
            while True:
                success, frame = camera.read()
                if not success:
                    raise RuntimeError("Could not read a frame from the webcam.")

                frame = cv2.flip(frame, 1)
                height, width = frame.shape[:2]
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                frame_timestamp_ms = max(
                    frame_timestamp_ms + 1, time.monotonic_ns() // 1_000_000
                )
                results = landmarker.detect_for_video(image, frame_timestamp_ms)

                pinch_ratio = 1.0
                pinch_position = None
                index_position = None
                drawing_shape = False
                if results.hand_landmarks:
                    landmarks = results.hand_landmarks[0]
                    _draw_hand(frame, landmarks, width, height)
                    pinch_ratio, pinch_position = _pinch_data(
                        landmarks, width, height
                    )
                    index_landmark = landmarks[INDEX_TIP]
                    index_position = (
                        int(index_landmark.x * width),
                        int(index_landmark.y * height),
                    )
                    drawing_shape = (
                        pinch_ratio > PINCH_OFF_RATIO
                        and _is_index_only(landmarks, width, height)
                    )

                if pinch_ratio < PINCH_ON_RATIO:
                    pinch_active = True
                elif pinch_ratio > PINCH_OFF_RATIO:
                    pinch_active = False
                else:
                    pinch_active = pinch_was_active

                if pinch_active and pinch_position is not None:
                    if not pinch_was_active:
                        for candidate in reversed(objects):
                            candidate_position = candidate["position"]
                            grab_radius = max(
                                math.hypot(float(x), float(y))
                                for x, y in candidate["shape"]
                            ) + 25
                            if math.hypot(
                                pinch_position[0] - candidate_position[0],
                                pinch_position[1] - candidate_position[1],
                            ) <= grab_radius:
                                dragged_object = candidate
                                drag_offset = (
                                    candidate_position[0] - pinch_position[0],
                                    candidate_position[1] - pinch_position[1],
                                )
                                break
                    if dragged_object is not None:
                        dragged_object["position"] = (
                            pinch_position[0] + drag_offset[0],
                            pinch_position[1] + drag_offset[1],
                        )
                    pinch_was_active = True
                    status = (
                        f"Moving {dragged_object['label'].lower()} - release to place"
                        if dragged_object is not None
                        else "Pinch near a shape to grab it"
                    )
                    status_color = (0, 255, 255)
                    cv2.circle(frame, pinch_position, 12, (0, 255, 255), 3)
                else:
                    if pinch_was_active:
                        dragged_object = None
                        pinch_was_active = False
                    if objects:
                        status = (
                            f"{len(objects)} object(s) - draw another or pinch to move"
                        )
                        status_color = (0, 255, 0)
                    else:
                        status = "Raise index finger and trace a closed shape"
                        status_color = (255, 255, 255)

                if drawing_shape and index_position is not None:
                    if not index_path or math.hypot(
                        index_position[0] - index_path[-1][0],
                        index_position[1] - index_path[-1][1],
                    ) >= 5:
                        index_path.append(index_position)
                    if len(index_path) >= 4:
                        cv2.polylines(
                            frame,
                            [np.array(index_path, dtype=np.int32)],
                            False,
                            (255, 200, 0),
                            3,
                        )
                        if math.hypot(
                            index_position[0] - index_path[0][0],
                            index_position[1] - index_path[0][1],
                        ) <= SHAPE_CLOSE_DISTANCE:
                            completed_shape = _completed_shape(
                                index_path, width, height
                            )
                            if completed_shape is not None:
                                position, shape, label = completed_shape
                                objects.append(
                                    {
                                        "position": position,
                                        "shape": shape,
                                        "label": label,
                                    }
                                )
                                index_path.clear()
                                status = f"{label} created - draw another shape"
                                status_color = (0, 255, 0)
                    if index_path:
                        status = "Trace a large shape; return to its start"
                        status_color = (255, 200, 0)
                elif not pinch_active:
                    index_path.clear()

                for shape_object in objects:
                    _draw_object(
                        frame,
                        shape_object["position"],
                        shape_object["shape"],
                        shape_object["label"],
                    )

                cv2.putText(
                    frame,
                    f"Pinch ratio: {pinch_ratio:.2f}",
                    (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                )

                cv2.putText(
                    frame,
                    status,
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    status_color,
                    2,
                )
                cv2.putText(
                    frame,
                    "Index finger: draw more shapes  Pinch: move  R: clear all  Q: quit",
                    (20, height - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                )
                cv2.imshow("Virtual Object Placement", frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("r"):
                    objects.clear()
                    dragged_object = None
                    pinch_was_active = False
                    index_path.clear()
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    create_virtual_object()
2