
import cv2


class CameraManager:
    def __init__(self, camera_index=2):
        self.camera_index = camera_index
        self.cap = None
        self.open(camera_index)

    def open(self, camera_index):
        """Open a camera and replace the currently active camera."""
        new_cap = cv2.VideoCapture(camera_index)

        if not new_cap.isOpened():
            new_cap.release()
            raise RuntimeError(f"Could not open camera {camera_index}")

        # Release the previous camera only after the new one opens.
        if self.cap is not None:
            self.cap.release()

        self.cap = new_cap
        self.camera_index = camera_index

    def switch(self, camera_index):
        self.open(camera_index)

    def read(self):
        if self.cap is None:
            return False, None

        return self.cap.read()

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
