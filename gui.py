#gui.py
from tkinter import *
from tkinter import ttk

#Make sure the camera is released when the window is closed
def on_close(cap, root):
    cap.release()
    root.destroy()

def make_gui(cap, update, hands):
    """
    Creates and launches the main Tkinter application.
    The application consists of:
        - A header displaying the application title.
        - A video panel displaying the camera feed.
        - A configuration panel displaying the current prediction.
    Args:
        cap (cv2.VideoCapture):
            OpenCV video capture object used to retrieve camera frames.
        update (function):
            Callback function responsible for processing camera frames,
            detecting hand landmarks and displaying the video.
        hands (mediapipe Hands):
            MediaPipe Hands object used for hand landmark detection.
    Returns:
        None
    """
    # A root window for displaying objects
    # Create main window
    root = Tk()
    root.title("Hand Gesture Recognition")
    root.geometry("1400x800")
    root.protocol("WM_DELETE_WINDOW", lambda: on_close(cap, root))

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
    prediction_var = StringVar(value="Prediction: None")
    prediction_label = ttk.Label(
        configuration_panel,
        textvariable=prediction_var
    )
    prediction_label.pack(anchor="w", pady=10)
    # ==============================
    # START APPLICATION
    # ==============================

    update(cap=cap, hands=hands, canvas=canvas, root=root, prediction_var=prediction_var)

    root.mainloop()
