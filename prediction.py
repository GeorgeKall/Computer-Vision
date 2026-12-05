# prediction.py
import cv2
import mediapipe as mp
import numpy as np
import torch
from model_class import MyModel 
from tkinter import *
from gui import make_gui

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="google.protobuf")

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Load trained model
with open("data/model.pkl", "rb") as f:
    model = MyModel()
    model.load_state_dict(torch.load(f, weights_only=True))
    model.eval()


#Method for taking the image from cv2 and creating a PhotoImage that we can display in the Tkinter
def photo_image(img):
    """
    Converts an OpenCV image into a Tkinter PhotoImage.
    OpenCV images use the BGR colour format, whereas Tkinter
    expects RGB. This method converts the image and creates
    a PhotoImage that can be displayed on a Tkinter Canvas.
    Args:
        img (numpy.ndarray):
            Image captured by OpenCV in BGR format.
    Returns:
        PhotoImage:
            Tkinter-compatible image object.
    """
    h, w = img.shape[:2]
    data = f'P6 {w} {h} 255 '.encode() + img[..., ::-1].tobytes()
    return PhotoImage(width=w, height=h, data=data, format='PPM')

#Method for updating the frame everytime with the prediction 
def update(cap, hands, canvas, root, prediction_var):
    """
    Captures and processes a camera frame, detects hand landmarks
    and predicts the corresponding hand gesture.
    The processed frame is displayed on the Tkinter Canvas.
    The prediction label is updated whenever a hand is detected.
    This method schedules itself using root.after(), allowing
    the camera feed to update continuously without blocking
    Tkinter's event loop.
    Args:
        cap (cv2.VideoCapture):
            OpenCV camera capture object.
        hands (mediapipe Hands):
            MediaPipe Hands object used for landmark detection.
        canvas (tkinter.Canvas):
            Canvas used to display the camera feed.
        root (tkinter.Tk):
            Main Tkinter application window.
        prediction_var (tkinter.StringVar):
            Variable used to update the prediction label.
    Returns:
        None
    """
    ret, frame = cap.read()
    if not ret:
        return

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    prediction = None

    # Draw landmarks on the frame
    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            
            mp_drawing.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
    if result.multi_hand_world_landmarks:
        for hand_landmarks in result.multi_hand_world_landmarks:
            # Extract landmark positions into a flat list
            data_row = []
            for lm in hand_landmarks.landmark:
                data_row += [lm.x, lm.y, lm.z]

            # Predict gesture
            data_row = np.array(data_row).reshape(1, -1)
            # Make input into a tensor
            data_tensor = torch.from_numpy(data_row).to(torch.float32)
            prediction = int(torch.argmax(torch.softmax(model(data_tensor), dim=1)))
            prediction = prediction + 1 # add 1 to the prediction cause we want to predict labels 1-5
            prediction_var.set(f"Prediction: {prediction}")
     # # Show prediction on screen
    # if prediction:
    #     cv2.putText(
    #         frame,
    #         f"Prediction: {prediction}",
    #         (10, 40),
    #         cv2.FONT_HERSHEY_SIMPLEX,
    #         1.2,
    #         (0, 255, 0),
    #         3,
    #         cv2.LINE_AA,
    #     )
    photo = photo_image(frame)
    canvas.create_image(0, 0, image=photo, anchor=NW)
    canvas.image = photo
    root.after(15,lambda: update(
            cap=cap,
            hands=hands,
            canvas=canvas,
            root=root,
            prediction_var=prediction_var
        )
)


def main ():
    """
    Main entry point of the application.
    Initialises the camera and MediaPipe Hands solution, then launches the Tkinter GUI.
    MediaPipe resources are automatically released when the application exits.
    """
    # Initialise camera
    cap = cv2.VideoCapture(2) #change here which camera we are using if system has multiple

    with mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    ) as hands:
        #Create the gui
        make_gui(cap=cap, update=update, hands=hands)


if __name__ == "__main__":
    main()

