import cv2
from fer import FER
from fer import Video
import pygame
import os
import streamlit as st
import pandas as pd
from datetime import datetime
import telegram
from telegram.ext import Updater, MessageHandler, Filters, CommandHandler
from telegram import Update
import tempfile
import moviepy.editor as mp
import tensorflow as tf


# -------------------------------
# Initialize audio (alarm)
# -------------------------------
def init_audio(audio_path):
    audio_path = os.path.abspath(audio_path)
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    pygame.mixer.init()
    pygame.mixer.music.load(audio_path)
    print(f"[INFO] Loaded alarm sound: {audio_path}")

# Path to your alarm audio file
ALARM_FILE = r"C:\Users\Admin\Desktop\vsc projects\human_emotion\audio.wav"  # <-- Change to your path
init_audio(ALARM_FILE)

# -------------------------------
# Initialize emotion detector
# -------------------------------
detector = FER(mtcnn=True)  # Use MTCNN for better accuracy

# -------------------------------
# Streamlit UI
# -------------------------------
st.title("🎭 Face Reaction Monitoring with Emotions")

# Session states
if "run_camera" not in st.session_state:
    st.session_state.run_camera = False
if "log" not in st.session_state:
    st.session_state.log = []  # store logs

col1, col2, col3 = st.columns(3)
if col1.button("▶️ Start Camera"):
    st.session_state.run_camera = True
if col2.button("⏹ Stop Camera"):
    st.session_state.run_camera = False

# Choose either Webcam or Telegram Bot for image upload
upload_method = st.selectbox("Choose image upload method", ["Webcam", "Telegram Bot"])

# -------------------------------
# CSV file setup
# -------------------------------
CSV_FILE = "emotion_logs.csv"

def save_log_to_csv(timestamp, status, emotion, score):
    new_entry = pd.DataFrame([[timestamp, status, emotion, score]],
                             columns=["Timestamp", "Status", "Emotion", "Score"])
    if not os.path.exists(CSV_FILE):
        new_entry.to_csv(CSV_FILE, index=False)
    else:
        new_entry.to_csv(CSV_FILE, mode="a", header=False, index=False)

# Download button
if os.path.exists(CSV_FILE):
    with open(CSV_FILE, "rb") as file:
        col3.download_button("📥 Download Logs", file, file_name="emotion_logs.csv", mime="text/csv")

stframe = st.empty()      # video feed
log_panel = st.empty()    # log messages

# -------------------------------
# Handle Telegram Bot image upload
# -------------------------------
TELEGRAM_BOT_TOKEN = "8029238300:AAFwLXIHqrL8wVKblK3xPdymatlIPBXIJo4"

def process_telegram_image(update: Update, context):
    file = update.message.photo[-1].get_file()
    temp_file = tempfile.NamedTemporaryFile(delete=False)
    file.download(temp_file.name)
    frame = cv2.imread(temp_file.name)
    process_frame(frame, update.message.chat_id)

def process_frame(frame, chat_id=None):
    results = detector.detect_emotions(frame)

    for face in results:
        (x, y, w, h) = face["box"]
        emotions = face["emotions"]

        # Get dominant emotion
        dominant_emotion = max(emotions, key=emotions.get)
        emotion_score = emotions[dominant_emotion] * 100  # convert to %

        # Draw face rectangle
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Map to categories + alarm logic
        if dominant_emotion == "happy" and emotion_score > 50:
            status = "😀 Happy"
            pygame.mixer.music.stop()

        elif dominant_emotion == "sad" and emotion_score > 40:
            status = "😞 Sad"
            if not pygame.mixer.music.get_busy():
                pygame.mixer.music.play(-1)

        elif dominant_emotion in ["angry", "disgust", "fear"] and emotion_score > 40:
            status = "🤒 Not Well"
            if not pygame.mixer.music.get_busy():
                pygame.mixer.music.play(-1)

        elif dominant_emotion in ["neutral"] and emotion_score > 60:
            status = "😴 Tired/Neutral"
            if not pygame.mixer.music.get_busy():
                pygame.mixer.music.play(-1)

        else:
            status = f"{dominant_emotion} ({emotion_score:.1f}%)"
            pygame.mixer.music.stop()

        # Show emotion text on frame
        cv2.putText(frame, status, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        # Add log entry
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_entry = f"[{timestamp}] {status}"
        st.session_state.log.insert(0, log_entry)  # newest on top

        # Save log into CSV
        save_log_to_csv(timestamp, status, dominant_emotion, round(emotion_score, 2))

    # Convert frame to RGB for Streamlit
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    stframe.image(frame_rgb, channels="RGB")

    # Show logs (latest 10)
    log_panel.write("\n".join(st.session_state.log[:10]))

# Initialize Telegram bot and handlers
def start(update: Update, context):
    update.message.reply_text("Hello! Send me an image and I will analyze the emotions.")

updater = Updater(TELEGRAM_BOT_TOKEN, use_context=True)
dispatcher = updater.dispatcher
dispatcher.add_handler(CommandHandler("start", start))
dispatcher.add_handler(MessageHandler(Filters.photo, process_telegram_image))

# Start Telegram bot (if applicable)
if upload_method == "Telegram Bot":
    st.write("Waiting for image from Telegram Bot...")
    updater.start_polling()

# -------------------------------
# Camera loop (if webcam selected)
# -------------------------------
if upload_method == "Webcam":
    cap = cv2.VideoCapture(0)

    while st.session_state.run_camera:
        ret, frame = cap.read()
        if not ret:
            break

        process_frame(frame)

    cap.release()
    pygame.mixer.music.stop()