import cv2
from mediapipe.tasks.python.vision import hand_landmarker
from mediapipe.tasks.python.vision.core.image import Image, ImageFormat

MODEL_PATH = "hand_landmarker.task"

# Detect tangan
with hand_landmarker.HandLandmarker.create_from_model_path(MODEL_PATH) as hands:

    def finger_up(tip, pip, landmarks):
        return landmarks[tip].y < landmarks[pip].y


    def is_peace(landmarks):

        index_up = finger_up(8, 6, landmarks)
        middle_up = finger_up(12, 10, landmarks)

        ring_up = finger_up(16, 14, landmarks)
        pinky_up = finger_up(20, 18, landmarks)

        return (
            index_up
            and middle_up
            and not ring_up
            and not pinky_up
        )

    cap = cv2.VideoCapture(0)

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = Image(ImageFormat.SRGB, rgb)
        hand_result = hands.detect(mp_image)

        peace_detected = False
        if hand_result.hand_landmarks:
            for landmarks in hand_result.hand_landmarks:
                if is_peace(landmarks):
                    peace_detected = True
                    break

        if peace_detected:
            frame = cv2.GaussianBlur(frame, (61, 61), 0)

        cv2.imshow("Peace Blur", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
