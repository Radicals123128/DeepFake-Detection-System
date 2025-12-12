import sys
print("Python executable:", sys.executable)
print("Python path:", sys.path)

try:
    import numpy
    print("NumPy imported successfully, version:", numpy.__version__)
except ImportError as e:
    print("Failed to import NumPy:", e)

try:
    import cv2
    print("OpenCV imported successfully, version:", cv2.__version__)
except ImportError as e:
    print("Failed to import OpenCV:", e)

try:
    import flask
    print("Flask imported successfully, version:", flask.__version__)
except ImportError as e:
    print("Failed to import Flask:", e)

try:
    from app import app
    print("App imported successfully")
except ImportError as e:
    print("Failed to import app:", e)