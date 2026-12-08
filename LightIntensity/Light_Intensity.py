import argparse
import json
import math
from pathlib import Path

import cv2


CALIBRATION_SAMPLES = 30


def _mean_brightness(frame):
    height, width = frame.shape[:2]
    center_region = frame[height // 4 : 3 * height // 4, width // 4 : 3 * width // 4]
    grayscale = cv2.cvtColor(center_region, cv2.COLOR_BGR2GRAY)
    return float(grayscale.mean())


def _load_calibration(path):
    if not path.exists():
        return []

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not read calibration file {path}: {exc}") from exc

    if not isinstance(data, list):
        raise RuntimeError(f"Calibration file {path} must contain a list of points.")

    points = []
    for item in data:
        if not isinstance(item, dict):
            raise RuntimeError(f"Calibration file {path} contains an invalid point.")
        brightness = item.get("brightness")
        lux = item.get("lux")
        if (
            not isinstance(brightness, (int, float))
            or isinstance(brightness, bool)
            or not math.isfinite(brightness)
            or not isinstance(lux, (int, float))
            or isinstance(lux, bool)
            or not math.isfinite(lux)
            or lux <= 0
        ):
            raise RuntimeError(f"Calibration file {path} contains invalid values.")
        points.append((float(brightness), float(lux)))

    points.sort()
    if any(left[0] == right[0] for left, right in zip(points, points[1:])):
        raise RuntimeError(
            f"Calibration file {path} contains duplicate brightness readings."
        )
    return points


def _save_calibration(path, points):
    data = [
        {"brightness": brightness, "lux": lux}
        for brightness, lux in sorted(points)
    ]
    try:
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        raise RuntimeError(f"Could not save calibration file {path}: {exc}") from exc


def _estimate_lux(brightness, points):
    if len(points) < 2 or not points[0][0] <= brightness <= points[-1][0]:
        return None

    for (low_brightness, low_lux), (high_brightness, high_lux) in zip(
        points, points[1:]
    ):
        if low_brightness <= brightness <= high_brightness:
            fraction = (brightness - low_brightness) / (
                high_brightness - low_brightness
            )
            return low_lux + fraction * (high_lux - low_lux)
    return None


def _add_calibration_point(camera, path, points):
    try:
        lux = float(input("Enter the reference lux reading: ").strip())
    except ValueError:
        print("Please enter a valid number.")
        return
    if not math.isfinite(lux) or lux <= 0:
        print("Reference lux must be a positive, finite number.")
        return

    input(
        "Set the light to this level, keep the scene still, then press Enter "
        "to sample."
    )
    brightness_samples = []
    for _ in range(CALIBRATION_SAMPLES):
        success, frame = camera.read()
        if not success:
            raise RuntimeError("Could not read a frame while calibrating.")
        brightness_samples.append(_mean_brightness(frame))

    brightness = sum(brightness_samples) / len(brightness_samples)
    if any(existing_brightness == brightness for existing_brightness, _ in points):
        print("This brightness matches an existing calibration point; not saved.")
        return

    points.append((brightness, lux))
    points.sort()
    _save_calibration(path, points)
    print(
        f"Saved calibration point: brightness {brightness:.1f} -> {lux:g} lux "
        f"({len(points)} point(s))."
    )
    if len(points) < 2:
        print("Add at least one more point at a different light level to estimate lux.")


def measure_light_intensity(camera_index=0, calibration_path=None):
    if calibration_path is None:
        calibration_path = Path(__file__).with_name("lux_calibration.json")
    else:
        calibration_path = Path(calibration_path)
    points = _load_calibration(calibration_path)

    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(f"Could not open webcam at index {camera_index}.")

    window_name = "Webcam Lux Estimate"
    try:
        while True:
            success, frame = camera.read()
            if not success:
                raise RuntimeError("Could not read a frame from the webcam.")

            brightness = _mean_brightness(frame)
            estimated_lux = _estimate_lux(brightness, points)
            if estimated_lux is None:
                reading = "Lux estimate: calibrate / outside calibrated range"
                color = (0, 180, 255)
            else:
                reading = f"Estimated light: {estimated_lux:.1f} lux"
                color = (0, 255, 0)

            cv2.putText(
                frame,
                reading,
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
            )
            cv2.putText(
                frame,
                f"Camera brightness: {brightness:.1f}/255",
                (20, 68),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                "C: add calibration point   Q/Esc: quit",
                (20, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
            cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("c"):
                _add_calibration_point(camera, calibration_path, points)
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(
        description="Estimate light intensity in lux using a calibrated webcam."
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="webcam index to use (default: 0)",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        help="calibration JSON path (default: LightIntensity/lux_calibration.json)",
    )
    args = parser.parse_args()
    measure_light_intensity(args.camera, args.calibration)


if __name__ == "__main__":
    main()