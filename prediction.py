import cv2
import mediapipe as mp
import pickle
import numpy as np
import torch
from model_class import MyModel 
from tkinter import *
from tkinter import ttk
from PIL import Image, ImageTk

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="google.protobuf")


#Method for taking the image from cv2 and creating a PhotoImage that we can display in the Tkinter
def photo_image(img):
    h, w = img.shape[:2]
    data = f'P6 {w} {h} 255 '.encode() + img[..., ::-1].tobytes()
    return PhotoImage(width=w, height=h, data=data, format='PPM')

#Method for updating the frame everytime 
def update():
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
    root.after(15, update)

# Load trained model
with open("data/model.pkl", "rb") as f:
    model = MyModel()
    model.load_state_dict(torch.load(f, weights_only=True))
    model.eval()

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(2) #change here which camera we are using if system has multiple
prediction = None

with mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
) as hands:

    # A root window for displaying objects
    # Create main window
    root = Tk()
    root.title("Hand Gesture Recognition")
    root.geometry("1400x800")

    # Configure main window
    root.columnconfigure(0, weight=1)
    root.rowconfigure(1, weight=1)

    # ==============================
    # HEADER
    # ==============================

    header = ttk.Frame(root, padding=15)
    header.grid(row=0, column=0, sticky="ew")

    title = ttk.Label(
        header,
        text="Hand Gesture Recognition",
        font=("Arial", 22, "bold")
    )
    title.pack()

    # ==============================
    # MAIN CONTENT
    # ==============================

    main_grid = ttk.Frame(root, padding=10)
    main_grid.grid(row=1, column=0, sticky="nsew")

    # Configure columns (3:1 ratio)
    main_grid.columnconfigure(0, weight=3)
    main_grid.columnconfigure(1, weight=1)

    # Allow the content to expand vertically
    main_grid.rowconfigure(0, weight=1)

    # ==============================
    # VIDEO PANEL (LEFT)
    # ==============================

    video_panel = ttk.Frame(main_grid, padding=5)
    video_panel.grid(
        row=0,
        column=0,
        sticky="nsew"
    )

    # Video canvas
    canvas = Canvas(
        video_panel,
        width=900,
        height=700,
        bg="black"
    )
    canvas.pack(fill=BOTH, expand=True)

    # ==============================
    # CONFIGURATION PANEL (RIGHT)
    # ==============================

    configuration_panel = ttk.Frame(
        main_grid,
        padding=15,
        relief="groove"
    )
    configuration_panel.grid(
        row=0,
        column=1,
        sticky="nsew"
    )

    # Configuration title
    config_title = ttk.Label(
        configuration_panel,
        text="Configuration",
        font=("Arial", 16, "bold")
    )
    config_title.pack(pady=10)

    # Example configuration options
    camera_label = ttk.Label(
        configuration_panel,
        text="Camera settings"
    )
    camera_label.pack(anchor="w", pady=5)

    camera_button = ttk.Button(
        configuration_panel,
        text="Change camera"
    )
    camera_button.pack(fill=X, pady=5)

    prediction_label = ttk.Label(
        configuration_panel,
        text=f"Prediction: {prediction}"
    )
    prediction_label.pack(anchor="w", pady=10)
    # ==============================
    # START APPLICATION
    # ==============================

    update()

    root.mainloop()

    cap.release()





