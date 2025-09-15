import cv2
import mediapipe as mp
import pygame
import time

# --- Setup Pygame untuk audio ---
pygame.mixer.init()

# --- Load semua nada ---
sounds = {
    "do": pygame.mixer.Sound("sounds/do.wav"),
    "re": pygame.mixer.Sound("sounds/re.wav"),
    "mi": pygame.mixer.Sound("sounds/mi.wav"),
    "fa": pygame.mixer.Sound("sounds/fa.wav"),
    "sol": pygame.mixer.Sound("sounds/sol.wav"),
    "la": pygame.mixer.Sound("sounds/la.wav"),
    "si": pygame.mixer.Sound("sounds/si.wav"),
    "do_high": pygame.mixer.Sound("sounds/do_high.wav"),
}

# --- Mediapipe setup ---
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7)

cap = cv2.VideoCapture(0)

last_played = {}
cooldown = 0.2   # jeda antar nada
pressed_notes = set()  # nada yang sedang ditekan
MARGIN = 0.03   # toleransi ketukan (semakin besar makin mudah)

# --- Fungsi mainkan nada ---
def play_sound(note):
    now = time.time()
    if note not in last_played or now - last_played[note] > cooldown:
        sounds[note].play()
        last_played[note] = now
        return True
    return False

# --- Mapping jari ke nada dan sendi acuan ---
right_hand_notes = {
    4: ("do", 3),     # jempol kanan (tip vs joint 3)
    8: ("re", 6),     # telunjuk kanan (tip vs joint 6)
    12: ("mi", 10),   # tengah kanan (tip vs joint 10)
    16: ("fa", 14),   # manis kanan (tip vs joint 14)
    20: ("sol", 18)   # kelingking kanan (tip vs joint 18)
}

left_hand_notes = {
    4: ("la", 3),       # jempol kiri
    8: ("si", 6),       # telunjuk kiri
    12: ("do_high", 10) # tengah kiri
}

# --- Fungsi untuk teks dengan outline ---
def draw_text_with_outline(img, text, pos, font, scale, color, thickness):
    x, y = pos
    cv2.putText(img, text, (x+2, y+2), font, scale, (0, 0, 0), thickness+2, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)

# --- Main loop ---
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks and results.multi_handedness:
        for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            hand_label = results.multi_handedness[idx].classification[0].label
            mapping = right_hand_notes if hand_label == "Right" else left_hand_notes

            for lm_index, (note, joint_index) in mapping.items():
                lm_tip = hand_landmarks.landmark[lm_index]
                lm_joint = hand_landmarks.landmark[joint_index]

                x, y = int(lm_tip.x * w), int(lm_tip.y * h)

                # --- Logika klik: tip lebih rendah dari sendinya ---
                if lm_tip.y > lm_joint.y + MARGIN:
                    if note not in pressed_notes:
                        if play_sound(note):
                            draw_text_with_outline(frame, note.upper(), (x, y - 10),
                                                   cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                                                   (255, 255, 255), 3)
                        pressed_notes.add(note)
                else:
                    if note in pressed_notes:
                        pressed_notes.remove(note)

    cv2.imshow("Virtual Piano", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC untuk keluar
        break

cap.release()
cv2.destroyAllWindows()
