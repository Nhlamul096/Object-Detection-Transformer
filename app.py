from flask import Flask, request
from flask_socketio import SocketIO, emit
from flask_cors import CORS
import base64
import numpy as np
import cv2
import time
from datetime import datetime

# Import model/detection functions
from src.realtime import load_model, detect_signs

# Flask + Socket.IO setup
app = Flask(__name__)
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="eventlet")

# Load model at startup
print("Starting Sign Language Backend...")
load_model()

@app.route('/')
def index():
    return "Sign Language Backend is running. Mobile clients can connect via Socket.IO."

@app.route('/health')
def health():
    return {"status": "ok", "time": datetime.now().isoformat()}

# ───────────────────────────────────────────────
#   SOCKET.IO EVENTS
# ───────────────────────────────────────────────

@socketio.on('connect')
def handle_connect():
    print(f"[+] Client connected: {request.sid}")
    emit('connection_status', {
        'message': 'Connected to sign language server',
        'timestamp': datetime.now().isoformat()
    })

@socketio.on('disconnect')
def handle_disconnect():
    print(f"[-] Client disconnected: {request.sid}")

@socketio.on('frame')
def handle_frame(data):
    """
    Receives base64 image → runs DETR → sends result back
    """
    try:
        start_time = time.time()

        b64_image = data.get('image')
        if not b64_image:
            emit('detection_result', {'error': 'No image data received'}, room=request.sid)
            return

        # Decode image
        img_bytes = base64.b64decode(b64_image)
        nparr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame is None:
            emit('detection_result', {'error': 'Failed to decode image'}, room=request.sid)
            return

        # Run detection
        result = detect_signs(frame)

        processing_time_ms = round((time.time() - start_time) * 1000, 1)
        response = {
            'text': result.get('text', 'No sign detected'),
            'signs': result.get('signs', []),
            'confidence': result.get('confidence', 0.0),
            'processing_time_ms': processing_time_ms,
            'received_at': datetime.now().isoformat(),
            'original_timestamp': data.get('timestamp')
        }

        emit('detection_result', response, room=request.sid)
        print(f"Frame processed → {response['text']} ({processing_time_ms} ms)")

    except Exception as e:
        print(f"Frame processing error: {str(e)}")
        emit('detection_result', {'error': str(e)}, room=request.sid)

if __name__ == "__main__":
    print("Starting Socket.IO server on port 5000...")
    socketio.run(app, host="0.0.0.0", port=5000, debug=True, allow_unsafe_werkzeug=True)
