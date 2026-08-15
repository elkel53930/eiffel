import time
from picamera2 import Picamera2

picam2 = Picamera2()

config = picam2.create_still_configuration()
picam2.configure(config)
picam2.start()
time.sleep(1)  # let AE/AWB settle

timestamp = time.strftime("%Y%m%d_%H%M%S")
filename = f"capture_{timestamp}.jpg"
picam2.capture_file(filename)

picam2.stop()
print(f"Saved {filename} at resolution {config['main']['size']}")
