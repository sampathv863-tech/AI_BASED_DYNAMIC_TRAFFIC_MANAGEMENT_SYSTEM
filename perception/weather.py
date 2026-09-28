"""
perception/weather.py
OpenCV-based real-time adverse weather detection (Fog & Rain).
"""

from collections import deque
import cv2
import numpy as np


class WeatherAnalyzer:
    """
    Analyzes optical characteristics of video frames using contrast attenuation,
    Dark Channel Prior proxies, and frequency-domain edge gradients to detect
    fog and rain without heavy ML dependencies.
    """
    def __init__(self):
        self.rain_history = deque(maxlen=15)
        self.fog_history = deque(maxlen=15)

    def analyze(self, frame: np.ndarray) -> str:
        """
        Analyzes a single frame and returns: 'RAIN', 'FOG', or 'CLEAR'.
        """
        small = cv2.resize(frame, (320, 180))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)

        # 1. Fog Estimation: Contrast attenuation & Dark Channel Proxy
        _, sat, val = cv2.split(hsv)
        mean_sat = np.mean(sat)
        contrast = gray.std()

        kernel_dc = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        dark_channel = cv2.erode(np.min(small, axis=2), kernel_dc)
        dc_intensity = np.mean(dark_channel)

        is_fog = (contrast < 33.0 and dc_intensity > 75.0 and mean_sat < 55.0)

        # 2. Rain Estimation: Vertical gradient streaks & edge variance
        sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_ratio = (np.mean(np.abs(sobel_y)) + 1e-4) / (np.mean(np.abs(sobel_x)) + 1e-4)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()

        is_rain = (grad_ratio > 1.35 and laplacian_var > 65.0 and not is_fog)

        self.fog_history.append(is_fog)
        self.rain_history.append(is_rain)

        fog_score = sum(self.fog_history) / max(len(self.fog_history), 1)
        rain_score = sum(self.rain_history) / max(len(self.rain_history), 1)

        if fog_score > 0.6:
            return "FOG"
        if rain_score > 0.55:
            return "RAIN"
        return "CLEAR"