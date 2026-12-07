
import cv2
import mediapipe as mp
import numpy as np
import torch

import tkinter as tk
from PIL import Image, ImageTk

from gui import make_gui
from camera_manager import CameraManager
from model_manager import ModelManager
from PIL import Image, ImageTk, ImageOps


import warnings
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    module="google.protobuf"
)

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils



def update(
    camera_manager,
    hands,
    canvas,
    root,
    prediction_var,
    camera_status_var,
    model_manager,
    confidence_vars
):

    ret, frame = camera_manager.read()

    if not ret:
        camera_status_var.set("Camera unavailable")

        root.after(
            150,
            lambda: update(
                camera_manager, hands, canvas, root,
                prediction_var, camera_status_var,
                model_manager, confidence_vars
            )
        )
        return

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = hands.process(rgb)

    # ==============================
    # HAND LANDMARKS
    # ==============================

    if result.multi_hand_landmarks:

        for hand_landmarks in result.multi_hand_landmarks:

            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

    # ==============================
    # PREDICTION
    # ==============================

    if result.multi_hand_world_landmarks:

        for hand_landmarks in result.multi_hand_world_landmarks:

            data_row = []

            for lm in hand_landmarks.landmark:
                data_row.extend([lm.x, lm.y, lm.z])

            data_array = np.array(
                data_row,
                dtype=np.float32
            ).reshape(1, -1)

            data_tensor = torch.from_numpy(data_array)

            prediction, confidence_scores = model_manager.predict(
                data_tensor
            )

            prediction_var.set(
                f"Prediction: {prediction}"
            )

            # Update confidence only if supported by this model
            info = model_manager.get_info()

            if info.get("show_class_confidence", False):

                for class_name, confidence in zip(
                    info["class_labels"],
                    confidence_scores
                ):

                    confidence_vars[class_name].set(
                        f"{confidence * 100:.1f}%"
                    )

    else:

        prediction_var.set("Prediction: None")

        # Reset confidence when no hand is detected
        for variable in confidence_vars.values():
            variable.set("--")

    # ==============================
    # DISPLAY CAMERA
    # ==============================

    display_camera(frame, canvas)

    root.after(
        15,
        lambda: update(
            camera_manager,
            hands,
            canvas,
            root,
            prediction_var,
            camera_status_var,
            model_manager,
            confidence_vars
        )
    )



# ==============================
# MAIN
# ==============================

def main():

    camera_manager = CameraManager(camera_index=2)

    model_manager = ModelManager()

    with mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    ) as hands:

        make_gui(
            camera_manager=camera_manager,
            update=update,
            hands=hands,
            model_manager=model_manager
        )




def display_camera(frame, canvas):

    canvas_width = canvas.winfo_width()
    canvas_height = canvas.winfo_height()

    if canvas_width <= 1 or canvas_height <= 1:
        return

    # Convert OpenCV BGR to RGB
    frame_rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    image = Image.fromarray(frame_rgb)

    # Scale and crop to fill the ENTIRE canvas
    image = ImageOps.fit(
        image,
        (canvas_width, canvas_height),
        method=Image.Resampling.LANCZOS,
        centering=(0.5, 0.5)
    )

    photo = ImageTk.PhotoImage(image)

    # Replace the previous frame
    canvas.delete("all")

    canvas.create_image(
        0,
        0,
        image=photo,
        anchor=tk.NW
    )

    # Prevent garbage collection
    canvas.image = photo


if __name__ == "__main__":
    main()
