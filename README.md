# Fog Visibility & Vehicle Detection

A Streamlit web app that scores how visible the road is in foggy conditions and detects vehicles using YOLOv8. It works on images and on video.

## What it does

**Image mode**

1. You upload 7 or more fog images.
2. YOLOv8n detects vehicles in each image (cars, trucks, buses, bicycles, motorcycles) and draws boxes with a vehicle count.
3. Each image is contrast-enhanced (CLAHE) and four features are measured: brightness, contrast, sharpness and saturation.
4. A visibility index (0 to 100) and a condition label (`GOOD`, `CAUTION`, `POOR` or `CRITICAL`) are calculated for each image.
5. A Logistic Regression model is trained on the results and its accuracy and classification report are shown.
6. You upload one new image and get both the rule-based condition and the ML-predicted condition, with a confidence score, plus charts (distributions, pair plot, confusion matrix, prediction probabilities).

**Video mode**

1. You upload a video.
2. Every frame gets vehicle detection, the vehicle count, the visibility index and the condition label.
3. Each detected vehicle shows its position and whether it is moving up, moving down or stationary.
4. Press **Stop (q)** to end the video early.

## How the visibility index works

```
visibility_index = 0.40 * contrast_score
                 + 0.40 * sharpness_score
                 + 0.20 * saturation_score
```

Each score is scaled to 0 to 100 (contrast / 70, sharpness / 500, saturation / 100).

| Visibility index | Condition |
|---|---|
| 70 and above | GOOD |
| 40 to 69 | CAUTION |
| 20 to 39 | POOR |
| below 20 | CRITICAL |

Vehicles are only counted when the detector is at least 50% confident.

## Files

| File | Purpose |
|---|---|
| `app.py` | The application |
| `requirements.txt` | Python libraries to install |
| `packages.txt` | System libraries OpenCV needs on the server (used by Streamlit Community Cloud) |

## Run it on your own computer

You need Python 3.11.

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the `yolov8n.pt` weights automatically, so it needs an internet connection. The app opens at http://localhost:8501.

## Deploy it online (Streamlit Community Cloud)

1. Put `app.py`, `requirements.txt` and `packages.txt` in a GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **Create app** and choose **Deploy a public app from GitHub**.
4. Select your repository, keep the branch as `main`, and set the main file path to `app.py`.
5. Under **Advanced settings**, choose **Python 3.11**.
6. Click **Deploy**. The first build takes several minutes because it installs PyTorch and YOLO.

## Notes and limitations

- **Free hosting limits:** The free tier has limited memory. Long or high-resolution videos may be slow or hit the limit. If that happens, try a shorter video or reboot the app from **Manage app**.
- **Speed:** YOLO runs on a CPU, so video processing is slower than on a computer with a GPU.
- **Small training set:** The ML model is trained on only the images you upload (7 or more), so its accuracy figure is only a rough demonstration, not a reliable measure of performance.
- **Features measured after drawing:** In image mode the visibility features are calculated on the image after the detection boxes and text have been drawn on it. This slightly affects the scores.
- **Saved model files:** The trained model, scaler and label encoder are saved as `visibility_model.pkl`, `ml_scaler.pkl` and `label_encoder.pkl` in a temporary folder. They are not kept permanently when hosted online.
- **Sessions:** Uploaded images and results are held in memory for your browser session only.

## Built with

Streamlit, OpenCV, Ultralytics YOLOv8, scikit-learn, pandas, seaborn and matplotlib.
