# Usage

This project contains two main scripts:

- **image_viewer.py** – Main image processing, display, and saving logic.
- **image_source.py** – Provides image frames from either a real-time USB serial stream or from pre-recorded files.

---

## 1. Install dependencies
Requires **Python 3.9+**. Install packages:
```bash
pip install -r requirements.txt
```

> **Note**  
> - If you see `ModuleNotFoundError: _tkinter` on Linux, install:
>   ```bash
>   sudo apt-get install python3-tk       # Ubuntu/Debian  
>   sudo dnf install python3-tkinter      # Fedora
>   ```
> - If `cv2.createLineSegmentDetector` is missing, replace `opencv-python` with `opencv-contrib-python` in `requirements.txt` and reinstall.

---

## 2. Configure image source
In **image_source.py**, set `MODE`:

- **MODE = 1** – Real-time from USB serial
  - Configure `SERIAL_PORT`, `BAUDRATE`, and other serial parameters in the script.
  - Your device must send 320×240 RGB565 image data using the expected packet format (54-byte packets, 48-byte data payload, 0xA5 prefix, CRC8).
- **MODE = 2** – Playback from files
  - Place `.png` images (320×240) into the `samples` directory.
  - The script will loop through these images continuously.

---

## 3. Run the viewer
```bash
python image_viewer.py
```

---

## 4. Keyboard controls
- **`q`** – Quit the program  
- **`s`** – Manually save the current:
  - raw image
  - binary image
  - overlay image
  - result image
- **`c`** – Open a dialog to input creatinine concentration, then save the raw image with the filename format:
  ```
  YYYYMMDD-HHMMSS-ffffff_<creatinine>_creatinine.png
  ```
- **Auto save** – When exactly **two fitted lines** are detected, the program automatically saves both the raw and result images with center coordinates and angle in the filename.

---

## 5. Save location
All saved images are stored in:
```
./imgs
```
