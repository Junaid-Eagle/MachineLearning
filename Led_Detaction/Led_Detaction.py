import argparse
from pathlib import Path

import cv2


def _write_sensor_status(sensor_file, led_detected):
    led_status = "Blinked" if led_detected else "Not Blinked"
    sensor_file.write_text(
        f"[sensor]\nLED = {led_status}\n",
        encoding="utf-8",
    )


def _detect_bright_spots(frame, brightness_threshold, minimum_area):
    """Return bounding boxes for compact bright spots in a BGR frame."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    value_channel = hsv[:, :, 2]
    bright_mask = cv2.inRange(value_channel, brightness_threshold, 255)
    bright_mask = cv2.morphologyEx(
        bright_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )
    contours, _ = cv2.findContours(
        bright_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    frame_area = frame.shape[0] * frame.shape[1]
    maximum_area = frame_area * 0.1
    boxes = []
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        area = width * height
        if minimum_area <= area <= maximum_area:
            boxes.append((x, y, width, height))
    return boxes


def detect_leds(camera_index=0, brightness_threshold=220, minimum_area=5):
    """Show a live preview and mark compact bright spots as possible LEDs."""
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(f"Could not open webcam at index {camera_index}.")

    window_name = "LED Glow Detection"
    current_threshold = brightness_threshold
    sensor_file = Path(__file__).with_name("sensor.txt")
    led_detected = False

    def update_threshold(value):
        nonlocal current_threshold
        current_threshold = value

    try:
        _write_sensor_status(sensor_file, led_detected)
        cv2.namedWindow(window_name)
        cv2.createTrackbar(
            "Brightness threshold",
            window_name,
            brightness_threshold,
            255,
            update_threshold,
        )
        while True:
            success, frame = camera.read()
            if not success:
                raise RuntimeError("Could not read a frame from the webcam.")

            boxes = _detect_bright_spots(
                frame, current_threshold, minimum_area
            )
            current_led_detected = bool(boxes)
            if current_led_detected != led_detected:
                led_detected = current_led_detected
                _write_sensor_status(sensor_file, led_detected)

            for x, y, width, height in boxes:
                cv2.rectangle(
                    frame, (x, y), (x + width - 1, y + height - 1), (0, 255, 0), 2
                )
                cv2.putText(
                    frame,
                    "Possible LED",
                    (x, max(20, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    1,
                    cv2.LINE_AA,
                )

            if boxes:
                status = f"Bright spot(s) detected: {len(boxes)}"
                color = (0, 255, 0)
            else:
                status = "No bright spots detected"
                color = (0, 0, 255)
            cv2.putText(
                frame,
                status,
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
                cv2.LINE_AA,
            )
            led_status = "Blinked" if led_detected else "Not Blinked"
            cv2.putText(
                frame,
                f"LED = {led_status}",
                (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"Brightness threshold: {current_threshold}",
                (15, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                "Q/Esc: quit",
                (15, frame.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(
        description="Detect compact bright spots that may be glowing LEDs."
    )
    parser.add_argument(
        "--camera", type=int, default=0, help="webcam index to use (default: 0)"
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=220,
        help="minimum pixel brightness from 0 to 255 (default: 220)",
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=5,
        help="minimum bright spot area in pixels (default: 5)",
    )
    args = parser.parse_args()
    if not 0 <= args.threshold <= 255:
        parser.error("--threshold must be between 0 and 255.")
    if args.min_area < 1:
        parser.error("--min-area must be a positive integer.")

    detect_leds(args.camera, args.threshold, args.min_area)


if __name__ == "__main__":
    main()