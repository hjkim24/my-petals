"""Whole-board energy from the Jetson's INA3221 sensor (readable without root). None on other machines."""
import glob
import os
import threading
import time


def find_sensor():
    for label in glob.glob("/sys/bus/i2c/drivers/ina3221/*/hwmon/hwmon*/in*_label"):
        with open(label) as f:
            if f.read().strip() == "VDD_IN":
                folder, i = os.path.dirname(label), os.path.basename(label)[2:-6]
                return f"{folder}/in{i}_input", f"{folder}/curr{i}_input"


class Meter(threading.Thread):
    def __init__(self, files, period=0.05):
        super().__init__(daemon=True)
        self.files, self.period, self.total = files, period, 0.0
        self.last, self.watts = time.perf_counter(), self.read()
        self.lock = threading.Lock()

    def read(self):
        millis = []
        for name in self.files:  # millivolts, milliamps
            with open(name) as f:
                millis.append(int(f.read()))
        return millis[0] * millis[1] / 1e6

    def joules(self):
        with self.lock:
            now, watts = time.perf_counter(), self.read()
            self.total += (now - self.last) * (watts + self.watts) / 2
            self.last, self.watts = now, watts
            return self.total

    def run(self):
        while True:
            time.sleep(self.period)
            self.joules()


def start():
    files = find_sensor()
    if not files:
        return None
    meter = Meter(files)
    meter.start()
    return meter
