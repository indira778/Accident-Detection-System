import cv2
import numpy as np
import threading
import winsound
import tkinter as tk
from tkinter import messagebox
from detection_cnn import AccidentDetectionCNN
from dotenv import load_dotenv
import os
from twilio.rest import Client

# ========================
# Load environment variables
# ========================
load_dotenv()
TWILIO_SID = os.getenv("TWILIO_ACCOUNT_SID")
TWILIO_AUTH = os.getenv("TWILIO_AUTH_TOKEN")
TWILIO_FROM = os.getenv("TWILIO_FROM_NUMBER")
TWILIO_TO = os.getenv("EMERGENCY_NUMBER")

client = Client(TWILIO_SID, TWILIO_AUTH)

# ========================
# Initialize model
# ========================
font = cv2.FONT_HERSHEY_SIMPLEX
model = AccidentDetectionCNN("cnn_mobilenet_model.h5")

stop_beep = False

# ========================
# Functions
# ========================
def make_call():
    call = client.calls.create(
        twiml='<Response><Say>Alert! An accident has been detected. Please take immediate action.</Say></Response>',
        to=TWILIO_TO,
        from_=TWILIO_FROM
    )
    print(f"📞 Call initiated! Call SID: {call.sid}")

def continuous_beep():
    while not stop_beep:
        winsound.Beep(1000, 500)

def confirm_popup():
    global stop_beep
    beep_thread = threading.Thread(target=continuous_beep)
    beep_thread.start()

    root = tk.Tk()
    root.withdraw()
    response = messagebox.askyesno(
        "Accident Confirmation",
        "🚨 I detected an accident.\n\nIf you confirm this is an accident, please click Yes to send the emergency alert.\nClick No to cancel."
    )
    root.destroy()

    stop_beep = True
    beep_thread.join()

    if response:
        make_call()
        print("✅ Call confirmed and made.")
    else:
        print("❌ Call canceled.")

# ========================
# Main application
# ========================
def startapplication(video_source=0):
    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print(f"⚠ ERROR: Cannot open video file or camera: {video_source}")
        return

    frame_buffer = []
    buffer_size = 5
    threshold = 0.8

    while True:
        ret, frame = cap.read()
        if not ret or frame is None or frame.size == 0:
            print("ℹ️ No frame returned (video ended or camera lost)")
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        roi = cv2.resize(rgb_frame, (224, 224))
        roi = roi / 255.0
        roi = np.expand_dims(roi, axis=0)

        pred, prob = model.predict_accident(roi)
        accident_prob = prob[0][0]
        no_accident_prob = prob[0][1]

        frame_buffer.append(accident_prob)
        if len(frame_buffer) > buffer_size:
            frame_buffer.pop(0)

        avg_prob = np.mean(frame_buffer)
        pct = round(avg_prob * 100, 2)

        # Draw live confidence bars
        cv2.rectangle(frame, (10, 10), (300, 60), (0,0,0), -1)
        cv2.putText(frame, f"Accident: {accident_prob*100:.2f}%", (20, 30), font, 0.7, (0,0,255), 2)
        cv2.putText(frame, f"No Accident: {no_accident_prob*100:.2f}%", (20, 55), font, 0.7, (0,255,0), 2)

        # Trigger alert if average probability exceeds threshold
        if avg_prob > threshold:
            cv2.putText(frame, "🚨 ALERT: Accident Detected!", (20, 90), font, 0.7, (0,255,255), 2)
            confirm_popup()
            break

        cv2.imshow("Live Accident Detection", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

# ========================
# Run application
# ========================
if __name__ == "__main__":
    startapplication(0)  # or 0 for webcam
