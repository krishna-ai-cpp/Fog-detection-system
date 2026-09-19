import os
import tempfile

import cv2
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use("Agg")  # headless backend (no display on a server)
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
# The Keras imports below were never used in the original script. They are kept
# here commented out because TensorFlow adds ~500 MB to the deployment.
# Uncomment them (and add tensorflow to requirements.txt) if you need them.
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
# from tensorflow.keras.optimizers import Adam
from ultralytics import YOLO

st.set_page_config(page_title="Fog Visibility & Vehicle Detection", layout="wide")
st.title("Fog Visibility & Vehicle Detection")

# Where the trained model files are written (same file names as the original).
MODEL_DIR = os.environ.get("MODEL_DIR", tempfile.gettempdir())


@st.cache_resource
def load_yolo():
    return YOLO("yolov8n.pt")


model = load_yolo()


# ----------------------------------------------------------------------------
# Web helpers (these replace input(), cv2.imshow(), print() and plt.show(),
# none of which exist on a server)
# ----------------------------------------------------------------------------
def make_printer(log):
    """Returns a print() that collects text so it can be shown on the web page."""
    def _print(*args):
        log.append(" ".join(str(a) for a in args))
    return _print


def read_uploaded_image(uploaded_file):
    """Web replacement for cv2.imread(path)."""
    data = np.frombuffer(uploaded_file.getvalue(), np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def show_plot():
    """Web replacement for plt.show()."""
    st.pyplot(plt.gcf())
    plt.close("all")


# ----------------------------------------------------------------------------
# Original functions (unchanged)
# ----------------------------------------------------------------------------
def fog_related_function(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    brightness = np.mean(gray)
    contrast = np.std(gray)
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
    saturation = np.mean(hsv[:, :, 1]) / 255 * 100
    return {
        "brightness": brightness,
        "contrast": contrast,
        "sharpness": sharpness,
        "saturation": saturation
    }


def calculate_visibility_index(features):
    contrast_score = np.clip((features["contrast"] / 70) * 100, 0, 100)
    sharpness_score = np.clip((features["sharpness"] / 500) * 100, 0, 100)
    saturation_score = np.clip((features["saturation"] / 100) * 100, 0, 100)
    visibility_index = (
        0.40 * contrast_score +
        0.40 * sharpness_score +
        0.20 * saturation_score
    )
    return visibility_index


def determine_condition(index):
    if index >= 70:
        return "GOOD"
    elif index >= 40:
        return "CAUTION"
    elif index >= 20:
        return "POOR"
    else:
        return "CRITICAL"


def enhance_fog_img(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    cl = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8)).apply(l)
    enhanced_img = cv2.merge([cl, a, b])
    return cv2.cvtColor(enhanced_img, cv2.COLOR_LAB2BGR)


def detect_vehicles(model, img):
    results = model(img)
    vehicles = []
    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = model.names[class_id]
            if class_name in ["truck","car","bus", "bicycle","motorcycle"] and confidence >= 0.5:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                vehicles.append({
                    "class": class_name,
                    "confidence": confidence,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2
                })
    return vehicles


# ----------------------------------------------------------------------------
# Image mode, step 1: vehicle detection on every image (original for-loop)
# ----------------------------------------------------------------------------
def analyze_images(image_paths):
    log = []
    print = make_printer(log)

    results = []
    annotated = []

    for path in image_paths:
        img = read_uploaded_image(path)
        path = path.name

        if img is None:
            print(f"Could not read: {path}")
            continue

        vehicles = detect_vehicles(model, img)

        print(f"\nVehicles detected in {os.path.basename(path)}: {len(vehicles)}")

        for vehicle in vehicles:
            x1 = int(vehicle["x1"])
            y1 = int(vehicle["y1"])
            x2 = int(vehicle["x2"])
            y2 = int(vehicle["y2"])

            cv2.rectangle(
                img,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                img,
                f"{vehicle['class']} {vehicle['confidence']:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

        cv2.putText(
            img,
            f"Vehicle Count: {len(vehicles)}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        # cv2.imshow("Vehicle Detection", img) -> shown on the web page instead
        annotated.append((os.path.basename(path), cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))

        img = enhance_fog_img(img)
        features = fog_related_function(img)
        visibility = calculate_visibility_index(features)
        condition = determine_condition(visibility)

        results.append({
            "filename": os.path.basename(path),
            **features,
            "visibility_index": visibility,
            "condition": condition
        })

    return results, annotated, log


# ----------------------------------------------------------------------------
# Image mode, step 2: dataframe summary + ML training (original logic)
# ----------------------------------------------------------------------------
def build_and_train(results):
    log = []
    print = make_printer(log)
    out = {"log": log, "trained": False}

    if len(results) == 0:
        print("No data available.")
    else:
        df = pd.DataFrame(results)

        print("\nColumns:")
        print(df.columns)

        print("\nIndex:")
        print(df.index)

        print("\nShape:")
        print(df.shape)

        print("\nData Types:")
        print(df.dtypes)

        print("\nMissing Values:")
        print(df.isnull().sum())

        print("\nMemory Usage:")
        print(df.memory_usage(deep=True))

        print("\nStatistics:")
        print(df.describe(include="all"))

        feature_columns = [
            "brightness",
            "contrast",
            "sharpness",
            "saturation"
        ]

        X = df[feature_columns]
        y = df["condition"]

        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y)

        classes = np.unique(y_encoded)

        if len(classes) < 2:
            print("\nML training requires at least 2 classes.")
        else:
            try:
                X_train, X_test, y_train, y_test = train_test_split(
                    X,
                    y_encoded,
                    test_size=0.3,
                    random_state=42,
                )
            except ValueError:
                X_train, X_test, y_train, y_test = train_test_split(
                    X,
                    y_encoded,
                    test_size=0.3,
                    random_state=42
                )

            train_classes = np.unique(y_train)

            if len(train_classes) < 2:
                print("\nTraining data contains only one class.")
            else:
                scaler = StandardScaler()

                X_train_scaled = scaler.fit_transform(X_train)
                X_test_scaled = scaler.transform(X_test)

                class_weights = compute_class_weight(
                    class_weight="balanced",
                    classes=train_classes,
                    y=y_train
                )

                class_weights = dict(
                    zip(train_classes, class_weights)
                )

                model = LogisticRegression(
                    max_iter=1000,
                    class_weight=class_weights
                )

                model.fit(
                    X_train_scaled,
                    y_train
                )

                y_pred = model.predict(X_test_scaled)

                print("\nModel Accuracy:")
                print(accuracy_score(y_test, y_pred))

                print("\nClassification Report:")
                print(
                    classification_report(
                        y_test,
                        y_pred,
                        labels=model.classes_,
                        target_names=label_encoder.inverse_transform(
                            model.classes_
                        ),
                        zero_division=0
                    )
                )

                joblib.dump(
                    scaler,
                    os.path.join(MODEL_DIR, "ml_scaler.pkl")
                )

                joblib.dump(
                    model,
                    os.path.join(MODEL_DIR, "visibility_model.pkl")
                )

                joblib.dump(
                    label_encoder,
                    os.path.join(MODEL_DIR, "label_encoder.pkl")
                )

                print("\nModel saved successfully.")

                out.update(
                    trained=True,
                    df=df,
                    model=model,
                    scaler=scaler,
                    label_encoder=label_encoder,
                    feature_columns=feature_columns,
                    y_test=y_test,
                    y_pred=y_pred,
                )

    return out


# ----------------------------------------------------------------------------
# Image mode, step 3: prediction on a new image + all the plots (original logic)
# ----------------------------------------------------------------------------
def render_prediction(run, new_file):
    df = run["df"]
    model = run["model"]
    scaler = run["scaler"]
    label_encoder = run["label_encoder"]
    feature_columns = run["feature_columns"]
    y_test = run["y_test"]
    y_pred = run["y_pred"]

    log = []
    print = make_printer(log)

    im = read_uploaded_image(new_file)

    if im is None:
        print("Could not read new image.")
        st.text("\n".join(log))
    else:
        im = enhance_fog_img(im)

        new_features = fog_related_function(im)

        new_visibility = calculate_visibility_index(
            new_features
        )

        rule_condition = determine_condition(
            new_visibility
        )

        new_data = pd.DataFrame(
            [new_features],
            columns=feature_columns
        )

        new_scaled = scaler.transform(
            new_data
        )

        ml_prediction_encoded = model.predict(
            new_scaled
        )[0]

        ml_prediction = label_encoder.inverse_transform(
            [ml_prediction_encoded]
        )[0]

        probabilities = model.predict_proba(
            new_scaled
        )[0]

        prediction_confidence = (
            np.max(probabilities) * 100
        )

        print("\n========== ACTUAL PREDICTION ==========")

        print(f"Brightness: {new_features['brightness']:.2f}")

        print(f"Contrast: {new_features['contrast']:.2f}")

        print(f"Sharpness: {new_features['sharpness']:.2f}")

        print(f"Saturation: {new_features['saturation']:.2f}")

        print(f"Visibility Index: {new_visibility:.2f}")

        print(f"Rule-Based Condition: {rule_condition}")

        print(f"ML Predicted Condition: {ml_prediction}")

        print(f"Prediction Confidence: {prediction_confidence:.2f}%")

        st.text("\n".join(log))

        reim = cv2.resize(
            im,
            (500, 500)
        )

        cv2.putText(
            reim,
            f"Visibility: {new_visibility:.2f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        cv2.putText(
            reim,
            f"Rule: {rule_condition}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        cv2.putText(
            reim,
            f"ML: {ml_prediction}",
            (10, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        cv2.putText(
            reim,
            f"Confidence: {prediction_confidence:.1f}%",
            (10, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        # cv2.imshow("Actual Prediction", reim) -> shown on the web page instead
        st.image(cv2.cvtColor(reim, cv2.COLOR_BGR2RGB), caption="Actual Prediction")

        sns.countplot(
            data=df,
            x="condition"
        )

        plt.title(
            "Visibility Condition Distribution"
        )

        show_plot()

        sns.boxplot(
            data=df,
            y="contrast"
        )

        plt.title(
            "Contrast Distribution"
        )

        show_plot()

        sns.boxplot(
            data=df,
            y="sharpness"
        )

        plt.title(
            "Sharpness Distribution"
        )

        show_plot()

        sns.boxplot(
            data=df,
            y="saturation"
        )

        plt.title(
            "Saturation Distribution"
        )

        show_plot()

        sns.boxplot(
            data=df,
            y="brightness"
        )

        plt.title(
            "Brightness Distribution"
        )

        show_plot()

        sns.boxplot(
            data=df,
            y="visibility_index"
        )

        plt.title(
            "Visibility Index Distribution"
        )

        show_plot()

        sns.pairplot(
            df[
                [
                    "brightness",
                    "contrast",
                    "sharpness",
                    "saturation",
                    "visibility_index",
                    "condition"
                ]
            ],
            hue="condition"
        )

        show_plot()

        cm = confusion_matrix(
            y_test,
            y_pred,
            labels=model.classes_
        )

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            xticklabels=label_encoder.inverse_transform(
                model.classes_
            ),
            yticklabels=label_encoder.inverse_transform(
                model.classes_
            )
        )

        plt.title(
            "Confusion Matrix"
        )

        plt.xlabel(
            "Predicted"
        )

        plt.ylabel(
            "Actual"
        )

        show_plot()

        prediction_df = pd.DataFrame({
            "Condition":
                label_encoder.inverse_transform(
                    model.classes_
                ),
            "Probability":
                probabilities * 100
        })

        sns.barplot(
            data=prediction_df,
            x="Condition",
            y="Probability"
        )

        plt.title(
            "Prediction Probability"
        )

        plt.xlabel(
            "Visibility Condition"
        )

        plt.ylabel(
            "Probability (%)"
        )

        plt.ylim(
            0,
            100
        )

        show_plot()


# ----------------------------------------------------------------------------
# Video mode (original while-loop)
# ----------------------------------------------------------------------------
def run_video(video_path):
    cap = cv2.VideoCapture(video_path)

    try:
        if not cap.isOpened():
            st.error("Error opening video file.")
        else:
            # Replaces pressing "q" in the OpenCV window: clicking this button
            # interrupts the running loop.
            st.button("Stop (q)")
            frame_box = st.empty()
            movement_box = st.empty()

            prev_pos = None
            curr_pos = None

            while True:
                ret, frame = cap.read()

                if not ret:
                    break

                vehicles = detect_vehicles(
                    model,
                    frame
                )

                for vehicle in vehicles:
                    x1 = int(vehicle["x1"])
                    y1 = int(vehicle["y1"])
                    x2 = int(vehicle["x2"])
                    y2 = int(vehicle["y2"])

                    center_x = (x1 + x2) // 2
                    center_y = (y1 + y2) // 2

                    curr_pos = (
                        center_x,
                        center_y
                    )

                    if prev_pos is not None:
                        if curr_pos[1] < prev_pos[1]:
                            movement_box.text(
                                "Vehicle is moving up."
                            )
                        elif curr_pos[1] > prev_pos[1]:
                            movement_box.text(
                                "Vehicle is moving down."
                            )
                        else:
                            movement_box.text(
                                "Vehicle is stationary."
                            )

                    prev_pos = curr_pos

                    cv2.circle(
                        frame,
                        curr_pos,
                        5,
                        (0, 0, 255),
                        -1
                    )

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"{vehicle['class']} "
                        f"{vehicle['confidence']:.2f}",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Position: "
                        f"({center_x}, {center_y})",
                        (x1, y2 + 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 0, 0),
                        2
                    )

                cv2.putText(
                    frame,
                    f"Vehicle Count: "
                    f"{len(vehicles)}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                features = fog_related_function(
                    frame
                )

                visibility = calculate_visibility_index(
                    features
                )

                condition = determine_condition(
                    visibility
                )

                cv2.putText(
                    frame,
                    f"Visibility: "
                    f"{visibility:.2f}",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Condition: "
                    f"{condition}",
                    (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

                # cv2.imshow("Video Vehicle Tracking", frame) -> shown on the web page instead
                frame_box.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()


# ----------------------------------------------------------------------------
# Main page
# ----------------------------------------------------------------------------
choice = st.radio(
    "Enter 1 for Image Input or 2 for Video Input:",
    ["1", "2"],
    horizontal=True
)

if choice == "1":
    image_paths = st.file_uploader(
        "Upload the 7 fog images (originally fog1.jpg ... fog7.jpg)",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True
    )

    if st.button("Run analysis"):
        if len(image_paths) < 7:
            st.error("Please provide all 7 image paths.")
        else:
            with st.spinner("Detecting vehicles and training the model..."):
                results, annotated, detect_log = analyze_images(image_paths)
                run = build_and_train(results)
            run["annotated"] = annotated
            run["detect_log"] = detect_log
            st.session_state["image_run"] = run

    run = st.session_state.get("image_run")

    if run is not None:
        st.subheader("Vehicle Detection")
        st.text("\n".join(run["detect_log"]))
        for name, rgb in run["annotated"]:
            st.image(rgb, caption=name)

        st.subheader("Data summary and model training")
        st.text("\n".join(run["log"]))

        if run["trained"]:
            new_file = st.file_uploader(
                "Enter new image for prediction:",
                type=["jpg", "jpeg", "png"],
                key="new_image"
            )

            if new_file is not None:
                render_prediction(run, new_file)

elif choice == "2":
    uploaded_video = st.file_uploader(
        "Upload a video:",
        type=["mp4", "avi", "mov", "mkv"]
    )

    if uploaded_video is None:
        st.info("Upload a video file to begin.")
    elif st.button("Start video processing"):
        suffix = os.path.splitext(uploaded_video.name)[1] or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_video.getvalue())
            video_path = tmp.name

        try:
            run_video(video_path)
        finally:
            os.remove(video_path)
