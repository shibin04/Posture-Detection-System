import streamlit as st
import cv2
import mediapipe as mp
import numpy as np

st.title("Posture Detection App")

run = st.checkbox("Start Camera")

FRAME_WINDOW = st.image([])

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

while run:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)

    if results.pose_landmarks:
        mp_draw.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        shoulder = results.pose_landmarks.landmark[11]
        ear = results.pose_landmarks.landmark[7]

        shoulder_x = int(shoulder.x * w)
        ear_x = int(ear.x * w)

        if abs(ear_x - shoulder_x) > 40:
            text = "Bad Posture"
            color = (0, 0, 255)
        else:
            text = "Good Posture"
            color = (0, 255, 0)

        cv2.putText(frame, text, (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    FRAME_WINDOW.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

cap.release()