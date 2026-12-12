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

LED glow detection
------------------

Run the live LED glow detector:

    python Led_Detaction/Led_Detaction.py

The default webcam index is 0. Green boxes mark compact bright spots that may
be glowing LEDs. Adjust the live "Brightness threshold" slider in the preview
to tune sensitivity (lower values detect dimmer spots). Press Q or Esc to quit.
Use `--camera 1` to select another camera, `--threshold 200` to set the slider's
starting value, or `--min-area 8` to ignore smaller spots.
The preview and `Led_Detaction/sensor.txt` report `LED = Blinked` when a bright
spot is detected, or `LED = Not Blinked` otherwise.

This is a brightness-based visual detector, not an LED classifier; reflections
and other bright objects can also be marked. Camera exposure and lighting
affect detection, so adjust the threshold for your scene.

Radiometric thermal image
-------------------------

For a live camera preview, run:

    python ThermalImage/Thermal_Image.py

Live camera mode is the default when no input file is provided; `--live` is
also accepted. The default camera is index 0; use `--camera 1` for another
device. Press S to save a PNG snapshot and Q or Esc to quit. This applies a
pseudo-thermal color effect to the camera image only; it does not measure
temperature. A regular webcam or a colorized preview cannot provide body
temperature.

Export a temperature matrix from your radiometric thermal camera as a numeric
CSV file (comma-separated values) or a NumPy `.npy` file. Values must be
per-pixel temperatures in degrees Celsius, not a colorized camera screenshot.
Then run:

    python ThermalImage/Thermal_Image.py path\to\temperature_frame.csv

The program saves a colorized image beside the input and lets you select a
region to report its mean and maximum surface temperature. For example:

    python ThermalImage/Thermal_Image.py frame.csv --roi 20 15 40 30 --range 20 40

Use `--no-display` to process without opening windows, or `--output result.png`
to choose the output image path. A standard webcam or a thermal-camera preview
image cannot provide radiometric temperatures; use data exported by the
camera's radiometric software. Thermal surface readings are not clinical body
temperature measurements and must not be used to diagnose fever. Follow the
camera manufacturer's measurement guidance and use a clinical thermometer
when body temperature matters.

WhatsApp health check-in reminder
---------------------------------

`Reminder/WhatsApp.py` sends a health check-in reminder through the Twilio
WhatsApp API using the settings in `Reminder/reminder.txt`. Edit the mobile
number, date, time, and message fields in that file. Use a phone number in
international E.164 format, a `YYYY-MM-DD` date, and a 24-hour `HH:MM` time.
Times are interpreted in the computer's local timezone. The program uses only
Python's standard library.
Create a Twilio account and configure WhatsApp (the Twilio sandbox requires the
recipient to join it). Set these environment variables in PowerShell, using
your own Twilio credentials and sender number:

    $env:TWILIO_ACCOUNT_SID = "your-account-sid"
    $env:TWILIO_AUTH_TOKEN = "your-auth-token"
    $env:TWILIO_WHATSAPP_FROM = "+14155238886"

Run the reminder after editing the settings file:

    python Reminder\WhatsApp.py

The program must remain running until the scheduled time; stopping it cancels
that reminder. WhatsApp messages may not be suitable for sensitive health
information, so keep reminder text general.