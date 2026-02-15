import cv2
import threading
import time
import numpy as np
from deepface import DeepFace
from flask import Flask, Response, request, jsonify, render_template

app = Flask(__name__)

# ---------------- GLOBALS ---------------- #

camera = None
lock = threading.Lock()
output_frame = None
background_thread_running = True

camera_active = False
camera_is_on = False
camera_starting = False

EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral', 'excitement']
current_emotions = {em: 0.0 for em in EMOTIONS}

face_smooth_probs = {}
alpha = 0.6

# ---------------- FACE DETECTOR ---------------- #

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# ---------------- PRELOAD MODEL ---------------- #

print("🔥 Loading DeepFace model...")

DeepFace.analyze(
    np.zeros((48, 48, 3), dtype=np.uint8),
    actions=['emotion'],
    enforce_detection=False,
    silent=True
)

print("✅ DeepFace model loaded.")

# ---------------- FUNCTIONS ---------------- #

def smooth_emotion(face_key, probs_dict):
    if face_key not in face_smooth_probs:
        face_smooth_probs[face_key] = probs_dict.copy()
    else:
        smoothed = face_smooth_probs[face_key]
        for em in probs_dict:
            smoothed[em] = alpha * probs_dict[em] + (1 - alpha) * smoothed.get(em, 0.0)
    return face_smooth_probs[face_key]


def detect_emotion_probs(face_roi):
    try:
        small = cv2.resize(face_roi, (224, 224))

        result = DeepFace.analyze(
            small,
            actions=['emotion'],
            enforce_detection=False,
            silent=True
        )

        if isinstance(result, list):
            result = result[0]

        emotions = result.get('emotion', {})
        cleaned = {k.lower(): float(v) / 100.0 for k, v in emotions.items()}

        for em in EMOTIONS:
            cleaned.setdefault(em, 0.0)

        return cleaned

    except Exception as e:
        print("DeepFace error:", e)
        return {em: 0.0 for em in EMOTIONS}


def create_placeholder_frame(text="Camera off"):
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(frame, text, (150, 240),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    return frame


# ---------------- CAMERA THREAD ---------------- #

def capture_frames():
    global camera, output_frame
    global camera_active, camera_is_on, camera_starting
    global current_emotions

    while background_thread_running:

        try:

            # START CAMERA
            if camera_active and not camera_is_on and not camera_starting:
                camera_starting = True

                camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

                if camera.isOpened():
                    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    camera_is_on = True
                else:
                    camera = None
                    camera_is_on = False

                camera_starting = False

            # STOP CAMERA
            elif not camera_active and camera_is_on:
                if camera:
                    camera.release()
                camera = None
                camera_is_on = False

            # PROCESS FRAME
            if camera_is_on and camera:

                ret, frame = camera.read()

                if not ret:
                    continue

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                faces = face_cascade.detectMultiScale(
                    gray,
                    scaleFactor=1.1,
                    minNeighbors=5,
                    minSize=(60, 60)
                )

                with lock:

                    global_emotions = {em: 0.0 for em in EMOTIONS}
                    face_count = 0

                    for (x, y, w, h) in faces:

                        face_roi = frame[y:y+h, x:x+w]
                        raw_probs = detect_emotion_probs(face_roi)

                        key = (x//10, y//10, w//10, h//10)
                        smoothed = smooth_emotion(key, raw_probs)

                        happy = smoothed.get('happy', 0)
                        surprise = smoothed.get('surprise', 0)

                        excitement = (
                            (happy + surprise) / 2
                            if happy > 0.5 and surprise > 0.3 else 0
                        )

                        smoothed['excitement'] = excitement

                        for em in EMOTIONS:
                            global_emotions[em] += smoothed.get(em, 0.0)

                        face_count += 1

                        dominant = max(smoothed, key=lambda e: smoothed[e])
                        conf = smoothed[dominant]

                        text = dominant.capitalize() if conf > 0.6 else "😐"

                        cv2.rectangle(frame, (x, y), (x+w, y+h),
                                      (0, 255, 0), 2)

                        cv2.putText(frame, text, (x, y-10),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.7, (0, 255, 0), 2)

                    if face_count > 0:
                        current_emotions = {
                            em: global_emotions[em] / face_count
                            for em in EMOTIONS
                        }

                _, buffer = cv2.imencode('.jpg', frame)

                with lock:
                    output_frame = buffer.tobytes()

                continue

            # PLACEHOLDER
            placeholder = create_placeholder_frame("Camera off")

            _, buffer = cv2.imencode('.jpg', placeholder)

            with lock:
                output_frame = buffer.tobytes()

            time.sleep(0.03)

        except Exception as e:
            print("Thread error:", e)
            time.sleep(1)


# ---------------- STREAM ---------------- #

def generate_frames():
    global output_frame
    while True:
        with lock:
            if output_frame is None:
                continue
            frame = output_frame

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' +
               frame + b'\r\n')


# ---------------- ROUTES ---------------- #

@app.route('/')
def index():
    return render_template('index.html')   # ✅ FIXED


@app.route('/video_feed')
def video_feed():
    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


@app.route('/control')
def control():
    global camera_active
    action = request.args.get('action')

    if action == 'start':
        camera_active = True
        return jsonify({'status': 'start'})

    elif action == 'stop':
        camera_active = False
        return jsonify({'status': 'stop'})

    return jsonify({'error': 'invalid'}), 400


@app.route('/emotion_stats')
def emotion_stats():
    with lock:
        return jsonify(current_emotions.copy())


# ---------------- MAIN ---------------- #

if __name__ == '__main__':

    thread = threading.Thread(target=capture_frames)
    thread.daemon = True
    thread.start()

    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
import os

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
