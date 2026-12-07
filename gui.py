
import tkinter as tk
from tkinter import ttk


def make_gui(camera_manager, update, hands, model_manager):

    root = tk.Tk()
    root.title("Hand Gesture Recognition")
    root.geometry("1400x850")
    root.minsize(1000, 650)
    root.iconbitmap("assets/logo.ico")

    # ==============================
    # THEME
    # ==============================

    BG = "#101820"
    PANEL = "#1C2936"
    ACCENT = "#19B99A"
    TEXT = "#F0F4F8"
    MUTED = "#A0AEC0"

    root.configure(bg=BG)

    style = ttk.Style()
    style.theme_use("clam")

    style.configure(
        "TFrame",
        background=BG
    )

    style.configure(
        "Panel.TFrame",
        background=PANEL
    )

    style.configure(
        "TLabel",
        background=BG,
        foreground=TEXT,
        font=("Arial", 11)
    )

    style.configure(
        "Panel.TLabel",
        background=PANEL,
        foreground=TEXT,
        font=("Arial", 11)
    )

    style.configure(
        "Title.TLabel",
        background=BG,
        foreground=TEXT,
        font=("Arial", 21, "bold")
    )

    style.configure(
        "Prediction.TLabel",
        background=BG,
        foreground=ACCENT,
        font=("Arial", 21, "bold")
    )

    style.configure(
        "Section.TLabel",
        background=PANEL,
        foreground=ACCENT,
        font=("Arial", 13, "bold")
    )

    style.configure(
        "TButton",
        font=("Arial", 10, "bold"),
        padding=8
    )

    style.map(
        "TButton",
        background=[("active", ACCENT)]
    )

    # ==============================
    # MAIN WINDOW LAYOUT
    # ==============================

    root.columnconfigure(0, weight=1)
    root.rowconfigure(1, weight=1)

    # ==============================
    # HEADER
    # ==============================

    header = ttk.Frame(root, padding=15)
    header.grid(row=0, column=0, sticky="ew")

    header.columnconfigure(0, weight=1)

    title = ttk.Label(
        header,
        text="Hand Gesture Recognition",
        style="Title.TLabel"
    )
    title.grid(row=0, column=0, sticky="w")

    prediction_var = tk.StringVar(
        value="Prediction: None"
    )

    prediction_label = ttk.Label(
        header,
        textvariable=prediction_var,
        style="Prediction.TLabel"
    )
    prediction_label.grid(row=0, column=1, padx=20)

    # ==============================
    # MAIN CONTENT
    # ==============================

    main = ttk.Frame(root, padding=(15, 5, 15, 15))
    main.grid(row=1, column=0, sticky="nsew")

    main.columnconfigure(0, weight=4)
    main.columnconfigure(1, weight=1)
    main.rowconfigure(0, weight=1)

    # ==============================
    # VIDEO PANEL
    # ==============================

    video_panel = ttk.Frame(
        main,
        padding=5,
        style="Panel.TFrame"
    )

    video_panel.grid(
        row=0,
        column=0,
        sticky="nsew",
        padx=(0, 10)
    )

    video_panel.rowconfigure(0, weight=1)
    video_panel.columnconfigure(0, weight=1)

    canvas = tk.Canvas(
        video_panel,
        bg="black",
        highlightthickness=0
    )

    canvas.grid(
        row=0,
        column=0,
        sticky="nsew"
    )

    # ==============================
    # CONTROL PANEL
    # ==============================

    control = ttk.Frame(
        main,
        padding=15,
        style="Panel.TFrame"
    )

    control.grid(
        row=0,
        column=1,
        sticky="nsew"
    )

    # ---- MODEL SELECTION ----

    ttk.Label(
        control,
        text="MODEL CONFIGURATION",
        style="Section.TLabel"
    ).pack(anchor="w", pady=(5, 15))

    ttk.Label(
        control,
        text="Select model",
        style="Panel.TLabel"
    ).pack(anchor="w")

    model_var = tk.StringVar(
        value=model_manager.current_name
    )

    model_selector = ttk.Combobox(
        control,
        textvariable=model_var,
        values=list(model_manager.models.keys()),
        state="readonly"
    )

    model_selector.pack(fill="x", pady=8)

    # Model information

    ttk.Label(
        control,
        text="MODEL INFORMATION",
        style="Section.TLabel"
    ).pack(anchor="w", pady=(25, 10))

    model_info_var = tk.StringVar()

    model_info_label = ttk.Label(
        control,
        textvariable=model_info_var,
        style="Panel.TLabel",
        justify="left"
    )

    model_info_label.pack(anchor="w")

    def refresh_model_info():
        info = model_manager.get_info()

        model_info_var.set(
            f"Description: {info['description']}"
        )

    def change_model(event=None):
        selected = model_var.get()

        try:
            model_manager.load(selected)
            refresh_model_info()
            prediction_var.set("Prediction: None")
            refresh_confidence_panel()
        except Exception as error:
            prediction_var.set("Model loading failed")
            print(error)


    model_selector.bind(
        "<<ComboboxSelected>>",
        change_model
    )

    refresh_model_info()


    # ==============================
    # CLASS CONFIDENCE
    # ==============================

    ttk.Label(
        control,
        text="CLASS CONFIDENCE",
        style="Section.TLabel"
    ).pack(anchor="w", pady=(25, 10))

    confidence_frame = ttk.Frame(
        control,
        style="Panel.TFrame"
    )

    confidence_frame.pack(fill="x")

    confidence_vars = {}

    def refresh_confidence_panel():

        # Remove previous model's confidence rows
        for widget in confidence_frame.winfo_children():
            widget.destroy()

        confidence_vars.clear()

        info = model_manager.get_info()

        if not info.get("show_class_confidence", False):
            ttk.Label(
                confidence_frame,
                text="Confidence display not available",
                style="Panel.TLabel"
            ).pack(anchor="w")

            return

        for class_name in info["class_labels"]:

            row = ttk.Frame(
                confidence_frame,
                style="Panel.TFrame"
            )

            row.pack(fill="x", pady=4)

            ttk.Label(
                row,
                text=class_name,
                style="Panel.TLabel"
            ).pack(side="left")

            confidence_var = tk.StringVar(value="--")

            confidence_vars[class_name] = confidence_var

            ttk.Label(
                row,
                textvariable=confidence_var,
                style="Panel.TLabel"
            ).pack(side="right")

    refresh_confidence_panel()


    # ==============================
    # CAMERA CONFIGURATION
    # ==============================

    ttk.Label(
        control,
        text="CAMERA SETTINGS",
        style="Section.TLabel"
    ).pack(anchor="w", pady=(30, 10))

    ttk.Label(
        control,
        text="Camera index",
        style="Panel.TLabel"
    ).pack(anchor="w")

    camera_var = tk.StringVar(
        value=str(camera_manager.camera_index)
    )

    camera_selector = ttk.Combobox(
        control,
        textvariable=camera_var,
        values=["0", "1", "2", "3", "4"],
        state="normal"
    )

    camera_selector.pack(fill="x", pady=8)

    camera_status_var = tk.StringVar(
        value=f"Connected to camera {camera_manager.camera_index}"
    )

    camera_status = ttk.Label(
        control,
        textvariable=camera_status_var,
        style="Panel.TLabel",
        wraplength=220
    )

    camera_status.pack(anchor="w", pady=5)

    def change_camera():
        try:
            index = int(camera_var.get())

            camera_manager.switch(index)

            camera_status_var.set(
                f"Connected to camera {index}"
            )

            prediction_var.set("Prediction: None")

        except (ValueError, RuntimeError) as error:
            camera_status_var.set(
                f"Camera error: {error}"
            )

    camera_button = ttk.Button(
        control,
        text="Change camera",
        command=change_camera
    )

    camera_button.pack(fill="x", pady=8)

    # ==============================
    # CLEANUP
    # ==============================

    def on_close():
        root.destroy()
        camera_manager.release()

    root.protocol(
        "WM_DELETE_WINDOW",
        on_close
    )

    # ==============================
    # START APPLICATION
    # ==============================

    update(
        camera_manager=camera_manager,
        hands=hands,
        canvas=canvas,
        root=root,
        prediction_var=prediction_var,
        camera_status_var=camera_status_var,
        model_manager=model_manager,
        confidence_vars=confidence_vars
    )

    root.mainloop()
