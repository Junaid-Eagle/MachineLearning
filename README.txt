[Important Link]
http://keras.io/api/keras cv/models/

This is My First MachineLearning Project

Webcam live video
-----------------

Install OpenCV:/

    py -m pip install opencv-python

Run the webcam preview:

    python MachineLearning.py

The default camera is webcam index 0. Press Q or Esc in the preview window to
quit.

Webcam light-intensity estimate
-------------------------------

Install OpenCV if it is not already installed:

    py -m pip install opencv-python

Start the light-intensity program:

    python LightIntensity/Light_Intensity.py

The program uses webcam index 0. Press C in the preview to add a calibration
point: enter the lux value from a reference lux meter, set the light to that
level, and press Enter to sample the webcam. Add at least two points at
different light levels. The program saves them in
`LightIntensity/lux_calibration.json` and uses interpolation to estimate lux
within the calibrated range. Press Q or Esc to quit. Use `--camera 1` to choose
a different webcam index.

This is an approximate estimate, not a direct lux measurement. A webcam's
exposure, position, angle, and response to different light colors affect the
result. Keep the camera and settings consistent with calibration, and use a
dedicated lux meter when accurate measurements are required. The program does
not extrapolate outside the calibrated range.