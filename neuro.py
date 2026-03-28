import cv2
import mediapipe as mp
import numpy as np
import time
import pandas as pd

mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_mesh

hands = mp_hands.Hands(max_num_hands=1)
face_mesh = mp_face.FaceMesh(refine_landmarks=True)

cap = cv2.VideoCapture(0)

drawing_enabled = False

canvas = np.zeros((480, 640, 3), dtype=np.uint8)
prev_x, prev_y = 0, 0
blink_counter = 0
blink_time = time.time()

blink_count = 0
last_blink_time = 0
drawing_enabled = False
blink_detected = False
blink_start_time = 0
erase_mode=False
exit_by_hand=False
color = (0, 255, 0)  # Green default
data = []

def eye_aspect_ratio(landmarks, eye_indices):
    points = [(landmarks[i].x, landmarks[i].y) for i in eye_indices]

    vertical1 = np.linalg.norm(np.array(points[1]) - np.array(points[5]))
    vertical2 = np.linalg.norm(np.array(points[2]) - np.array(points[4]))
    horizontal = np.linalg.norm(np.array(points[0]) - np.array(points[3]))

    return (vertical1 + vertical2) / (2.0 * horizontal)

LEFT_EYE = [33, 160, 158, 133, 153, 144]

cv2.namedWindow("Neuro AirDraw", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("Neuro AirDraw", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

def is_open_palm(hand_landmarks):
    fingers = []

    # Tip IDs: thumb(4), index(8), middle(12), ring(16), pinky(20)
    tips = [4, 8, 12, 16, 20]

    for tip in tips:
        if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[tip - 2].y:
            fingers.append(1)
        else:
            fingers.append(0)

    return sum(fingers) == 5

def is_two_finger(hand_landmarks):
    fingers = []

    tips = [8, 12, 16, 20]  # ignore thumb for simplicity

    for tip in tips:
        if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[tip - 2].y:
            fingers.append(1)
        else:
            fingers.append(0)

    # Only index + middle up
    return fingers == [1, 1, 0, 0]

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # ---------------- HAND TRACKING ----------------
    result = hands.process(rgb)
    if result.multi_hand_landmarks:
        for handLms in result.multi_hand_landmarks:

            x = int(handLms.landmark[8].x * 640)
            y = int(handLms.landmark[8].y * 480)

    # ✌️ TWO FINGER → ERASE MODE
            if is_two_finger(handLms):
                erase_mode = True
            else:
                erase_mode = False

    # ✋ OPEN PALM → EXIT
            if is_open_palm(handLms):
                exit_by_hand = True

            if drawing_enabled:
                if erase_mode:
                    cv2.circle(canvas, (x, y), 20, (0,0,0), -1)  # erase
                else:
                    cv2.line(canvas, (prev_x, prev_y), (x, y), color, 5)

            prev_x, prev_y = x, y

    # ---------------- FACE + BLINK ----------------
    face_result = face_mesh.process(rgb)
    focus = "Distracted"

    if face_result.multi_face_landmarks:
        landmarks = face_result.multi_face_landmarks[0].landmark

        ear = eye_aspect_ratio(landmarks, LEFT_EYE)

        current_time = time.time()

        if ear < 0.2:
            if not blink_detected:
                blink_detected = True
                blink_start_time = current_time

        else:
            if blink_detected:
                blink_duration = current_time - blink_start_time
                blink_detected = False

        # Register blink
                if blink_duration < 0.5:
                    blink_count += 1

        # Check actions after short delay
                if current_time - last_blink_time > 1:
            
                    if blink_count == 1:
                        drawing_enabled = not drawing_enabled   # pause/resume
            
                    elif blink_count == 2:
                        canvas[:] = 0   # clear screen
            
                    blink_count = 0
                    last_blink_time = current_time
        # Simple focus: face center check
        nose = landmarks[1]
        if 0.3 < nose.x < 0.7:
            focus = "Focused"
    if exit_by_hand:
        break
    # ---------------- UI ----------------
    cv2.putText(frame, f"Drawing: {drawing_enabled}", (10,30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

    cv2.putText(frame, "Blink: Pause | Double Blink: Clear", (10,90),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 2)

    cv2.putText(frame, f"Focus: {focus}", (10,60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (0,255,0) if focus=="Focused" else (0,0,255), 2)

    cv2.putText(frame, "Blink to Control", (350,30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 2)
    
    cv2.putText(frame, f"Erase Mode: {erase_mode}", (10,120),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
            (0,0,255) if erase_mode else (255,255,255), 2)

    cv2.putText(frame, "Two Fingers: Erase | Palm: Exit", (10,150),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 2)
    
    frame = cv2.resize(frame, (640, 480))
    canvas = cv2.resize(canvas, (640, 480))
    combined = cv2.add(frame, canvas)
    cv2.imshow("Neuro AirDraw", combined)
    # ---------------- DATA LOGGING ----------------
    data.append({
        "time": time.time(),
        "blink_count": blink_counter,
        "focus": 1 if focus=="Focused" else 0
    })

    cv2.imshow("Neuro AirDraw", combined)

    if cv2.waitKey(1) & 0xFF == 27:
        break

# Save data
df = pd.DataFrame(data)
df.to_csv("session_data.csv", index=False)

cap.release()
cv2.destroyAllWindows()