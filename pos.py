import cv2
import mediapipe as mp
from mediapipe import solutions
mp_pose = solutions.pose
pose = mp_pose.Pose()
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

while True:
    success, frame = cap.read()
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)

    if results.pose_landmarks:
        mp_draw.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        # Get shoulder and ear
        shoulder = results.pose_landmarks.landmark[11]  # Left shoulder
        ear = results.pose_landmarks.landmark[7]        # Left ear

        shoulder_x = int(shoulder.x * w)
        ear_x = int(ear.x * w)

        # Check posture
        if abs(ear_x - shoulder_x) > 40:
            text = "Bad Posture"
            color = (0, 0, 255)
        else:
            text = "Good Posture"
            color = (0, 255, 0)

        cv2.putText(frame, text, (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    cv2.imshow("Posture Detector", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()