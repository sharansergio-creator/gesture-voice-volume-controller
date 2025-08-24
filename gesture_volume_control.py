import cv2
import mediapipe as mp
import numpy as np
import math
import threading
from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
import speech_recognition as sr

# ----------------- AUDIO SETUP -----------------
devices = AudioUtilities.GetSpeakers()
interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
volume = cast(interface, POINTER(IAudioEndpointVolume))

current_vol = 50
volume.SetMasterVolumeLevelScalar(current_vol / 100, None)

# ----------------- HAND TRACKING -----------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

# ----------------- VOICE CONTROL -----------------
def voice_control():
    global current_vol
    recognizer = sr.Recognizer()
    mic = sr.Microphone()
    
    while True:
        try:
            with mic as source:
                recognizer.adjust_for_ambient_noise(source)
                audio = recognizer.listen(source, timeout=5, phrase_time_limit=4)
            command = recognizer.recognize_google(audio).lower()
            print("🎙 Heard:", command)

            if "volume" in command:
                for word in command.split():
                    if word.isdigit():
                        num = int(word)
                        if 0 <= num <= 100:
                            current_vol = num
                            volume.SetMasterVolumeLevelScalar(current_vol / 100, None)
                            print(f"✅ Volume set to {current_vol}%")
            elif "mute" in command:
                volume.SetMute(1, None)
                print("🔇 Muted")
            elif "unmute" in command:
                volume.SetMute(0, None)
                print("🔊 Unmuted")

        except sr.WaitTimeoutError:
            continue  # ignore timeout and keep listening
        except sr.UnknownValueError:
            continue
        except sr.RequestError:
            print("⚠ Speech service error")
            continue

# Start voice control in a separate thread
threading.Thread(target=voice_control, daemon=True).start()

# ----------------- VIDEO LOOP -----------------
cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()
    if not success:
        break

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            lm_list = []
            h, w, c = img.shape
            for id, lm in enumerate(handLms.landmark):
                lm_list.append((int(lm.x * w), int(lm.y * h)))

            if lm_list:
                x1, y1 = lm_list[4]   # Thumb tip
                x2, y2 = lm_list[8]   # Index tip
                length = math.hypot(x2 - x1, y2 - y1)

                # Smooth volume change
                new_vol = int(np.interp(length, [20, 200], [0, 100]))
                if abs(new_vol - current_vol) > 2:
                    current_vol = new_vol
                    volume.SetMasterVolumeLevelScalar(current_vol / 100, None)

                # Draw UI
                cv2.circle(img, (x1, y1), 10, (255, 0, 0), -1)
                cv2.circle(img, (x2, y2), 10, (255, 0, 0), -1)
                cv2.line(img, (x1, y1), (x2, y2), (255, 0, 255), 2)

    # Display volume %
    cv2.putText(img, f'Volume: {current_vol}%', (30, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
    cv2.putText(img, "Press Q to Quit", (30, 450),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Volume Control (Hand + Voice)", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
