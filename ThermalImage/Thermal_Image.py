import argparse
from datetime import datetime
import os
from pathlib import Path

import cv2
import numpy as np


def _load_temperature_frame(path: Path) -> np.ndarray:
    """Load a 2D radiometric temperature frame in degrees Celsius."""
    try:
        if path.suffix.lower() == ".npy":
            temperatures = np.load(path, allow_pickle=False)
        elif path.suffix.lower() == ".csv":
            temperatures = np.loadtxt(path, delimiter=",", dtype=np.float32)
        else:
            raise RuntimeError("Input must be a CSV or NPY temperature matrix.")
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Could not load temperature matrix {path}: {exc}") from exc

    temperatures = np.asarray(temperatures, dtype=np.float32)
    if temperatures.ndim != 2 or min(temperatures.shape) < 2:
        raise RuntimeError("Temperature data must be a 2D matrix at least 2x2.")
    if not np.isfinite(temperatures).all():
        raise RuntimeError("Temperature data contains non-finite values.")
    return temperatures


def _create_thermal_image(
    temperatures: np.ndarray, minimum: float, maximum: float
) -> np.ndarray:
    if minimum == maximum:
        normalized = np.full(temperatures.shape, 127, dtype=np.uint8)
    else:
        normalized = np.clip(
            (temperatures - minimum) * (255.0 / (maximum - minimum)), 0, 255
        ).astype(np.uint8)
    return cv2.applyColorMap(normalized, cv2.COLORMAP_INFERNO)


def _parse_roi(
    roi: tuple[int, int, int, int], shape: tuple[int, int]
) -> tuple[int, int, int, int]:
    x, y, width, height = roi
    frame_height, frame_width = shape
    if (
        x < 0
        or y < 0
        or width <= 0
        or height <= 0
        or x + width > frame_width
        or y + height > frame_height
    ):
        raise RuntimeError(
            f"ROI {roi} is outside the temperature frame "
            f"({frame_width}x{frame_height})."
        )
    return roi


def _draw_color_scale(
    image: np.ndarray, minimum: float, maximum: float
) -> np.ndarray:
    scale_width = 28
    scale_height = min(image.shape[0], 256)
    gradient = np.linspace(255, 0, scale_height, dtype=np.uint8).reshape(-1, 1)
    gradient = np.repeat(gradient, scale_width, axis=1)
    color_scale = cv2.applyColorMap(gradient, cv2.COLORMAP_INFERNO)
    result = np.zeros(
        (max(image.shape[0], scale_height), image.shape[1] + 105, 3),
        dtype=np.uint8,
    )
    result[: image.shape[0], : image.shape[1]] = image
    top = (result.shape[0] - scale_height) // 2
    result[top : top + scale_height, image.shape[1] : image.shape[1] + scale_width] = (
        color_scale
    )
    cv2.putText(
        result,
        f"{maximum:.1f} C",
        (image.shape[1] + scale_width + 6, top + 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        result,
        f"{minimum:.1f} C",
        (image.shape[1] + scale_width + 6, top + scale_height),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return result


def generate_thermal_image(
    input_path: Path,
    output_path: Path | None = None,
    roi: tuple[int, int, int, int] | None = None,
    temperature_range: tuple[float, float] | None = None,
    display: bool = True,
) -> Path:
    """Render a radiometric temperature matrix and report surface temperatures."""
    input_path = Path(input_path)
    temperatures = _load_temperature_frame(input_path)

    if temperature_range is None:
        minimum = float(temperatures.min())
        maximum = float(temperatures.max())
    else:
        minimum, maximum = temperature_range
        if not np.isfinite((minimum, maximum)).all() or minimum >= maximum:
            raise RuntimeError("Temperature range must be finite and minimum < maximum.")

    thermal_image = _create_thermal_image(temperatures, minimum, maximum)
    if roi is None and display:
        roi = cv2.selectROI(
            "Select measurement region (Enter=confirm, Esc=skip)",
            thermal_image,
            fromCenter=False,
            showCrosshair=True,
        )
        cv2.destroyWindow("Select measurement region (Enter=confirm, Esc=skip)")
        if roi == (0, 0, 0, 0):
            roi = None
    elif roi is not None:
        roi = _parse_roi(roi, temperatures.shape)

    output_image = _draw_color_scale(thermal_image, minimum, maximum)
    print(
        f"Frame surface temperatures: min {temperatures.min():.2f} C, "
        f"mean {temperatures.mean():.2f} C, max {temperatures.max():.2f} C"
    )
    if roi is not None:
        x, y, width, height = _parse_roi(roi, temperatures.shape)
        region = temperatures[y : y + height, x : x + width]
        region_mean = float(region.mean())
        region_max = float(region.max())
        print(
            f"Selected region surface temperature: mean {region_mean:.2f} C, "
            f"max {region_max:.2f} C"
        )
        cv2.rectangle(
            output_image,
            (x, y),
            (x + width - 1, y + height - 1),
            (255, 255, 255),
            1,
        )
        cv2.putText(
            output_image,
            f"Surface mean {region_mean:.1f} C, max {region_max:.1f} C",
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    else:
        print("No region selected; showing the full-frame surface temperatures.")

    if output_path is None:
        output_path = input_path.with_name(f"{input_path.stem}_thermal.png")
    else:
        output_path = Path(output_path)
    if not cv2.imwrite(str(output_path), output_image):
        raise RuntimeError(f"Could not save thermal image to {output_path}.")
    print(f"Thermal image saved to: {output_path}")

    if display:
        cv2.imshow("Thermal image (surface temperature)", output_image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return output_path


def _create_pseudo_thermal_frame(frame: np.ndarray) -> np.ndarray:
    grayscale = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    grayscale = cv2.normalize(grayscale, None, 0, 255, cv2.NORM_MINMAX)
    thermal_view = cv2.applyColorMap(grayscale, cv2.COLORMAP_INFERNO)
    cv2.putText(
        thermal_view,
        "PSEUDO-THERMAL: visual effect only; no temperature data",
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        thermal_view,
        "S: save snapshot   Q/Esc: quit",
        (10, thermal_view.shape[0] - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return thermal_view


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
        f"Could not open camera at index {camera_index}. Tried "
        f"{', '.join(name for _, name in backends)}. Check the camera index, "
        "Windows camera permissions, and whether another app is using it. "
        "Some thermal cameras require their vendor SDK and cannot be opened "
        f"through OpenCV. Details: {details}"
    )


def capture_live_thermal_image(
    camera_index: int = 0, output_path: Path | None = None
) -> None:
    """Show a live pseudo-thermal view and save a snapshot when S is pressed."""
    camera = _open_camera(camera_index)
    try:
        while True:
            success, frame = camera.read()
            if not success:
                raise RuntimeError(
                    f"Opened camera {camera_index}, but could not read a frame."
                )

            thermal_view = _create_pseudo_thermal_frame(frame)
            cv2.imshow("Live pseudo-thermal view", thermal_view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                if output_path is None:
                    save_path = Path(
                        f"thermal_live_{datetime.now():%Y%m%d_%H%M%S}.png"
                    )
                else:
                    save_path = Path(output_path)
                save_path.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(save_path), thermal_view):
                    raise RuntimeError(f"Could not save thermal image to {save_path}.")
                print(f"Pseudo-thermal snapshot saved to: {save_path}")
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Display a live pseudo-thermal view or render a radiometric "
            "temperature matrix."
        )
    )
    parser.add_argument(
        "input",
        type=Path,
        nargs="?",
        help="camera-exported CSV or NPY file containing temperatures in Celsius",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help=(
            "capture live video from a connected camera and show a pseudo-thermal "
            "visualization (no temperature readings)"
        ),
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="camera index for live mode (default: 0)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="output PNG path (default: <input>_thermal.png)",
    )
    parser.add_argument(
        "--roi",
        type=int,
        nargs=4,
        metavar=("X", "Y", "WIDTH", "HEIGHT"),
        help="measurement region in temperature-matrix pixels",
    )
    parser.add_argument(
        "--range",
        type=float,
        nargs=2,
        metavar=("MIN_C", "MAX_C"),
        help="fixed color scale in Celsius (default: frame minimum and maximum)",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="save and report readings without opening image windows",
    )
    args = parser.parse_args()
    if args.input is None:
        if args.roi is not None or args.range is not None or args.no_display:
            parser.error("--roi, --range, and --no-display require a temperature file")
        capture_live_thermal_image(args.camera, args.output)
        return
    if args.live:
        parser.error("do not provide an input file with --live")

    generate_thermal_image(
        args.input,
        args.output,
        tuple(args.roi) if args.roi is not None else None,
        tuple(args.range) if args.range is not None else None,
        display=not args.no_display,
    )


if __name__ == "__main__":
    main()
