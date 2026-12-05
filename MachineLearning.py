import cv2


def capture_live_video(camera_index: int = 0) -> None:
    """Display a live webcam feed until the user presses Q or Esc."""
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(f"Could not open webcam at index {camera_index}.")

    try:
        while True:
            success, frame = camera.read()
            if not success:
                raise RuntimeError("Could not read a frame from the webcam.")

            cv2.imshow("Live Webcam (press Q or Esc to quit)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    capture_live_video()
