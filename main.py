import cv2
import numpy as np
import os
import vlc
import ctypes
import time
import threading
import argparse
from mtcnn import MTCNN
from keras_facenet import FaceNet
from sklearn.metrics.pairwise import cosine_similarity

class FaceRecognitionPipeline:
    def __init__(self, faces_dir='faces', threshold=0.6, detect_scale=0.5):
        self.detector = MTCNN()
        self.embedder = FaceNet()
        self.faces_dir = faces_dir
        self.threshold = threshold
        self.detect_scale = detect_scale
        
        self.known_names = []
        self.known_embeddings = []
        self.load_known_faces()
        
        # Pre-compute matrix for faster vectorized cosine similarity
        if len(self.known_embeddings) > 0:
            self.known_embeddings_matrix = np.vstack(self.known_embeddings)
        else:
            self.known_embeddings_matrix = np.array([])

    def extract_face(self, img, box):
        x, y, w, h = box
        img_h, img_w = img.shape[:2]
        
        # Proper handling of negative coordinates from MTCNN
        if x < 0:
            w += x
            x = 0
        if y < 0:
            h += y
            y = 0
            
        # Clamp width and height to not exceed actual image boundaries
        w = min(w, img_w - x)
        h = min(h, img_h - y)
        
        if w <= 0 or h <= 0:
            return None
            
        face = img[y:y+h, x:x+w]
        if face.size == 0:
            return None
        face = cv2.resize(face, (160, 160))
        return face

    def get_embedding(self, face):
        face = face.astype('float32')
        face = np.expand_dims(face, axis=0)
        return self.embedder.embeddings(face)[0]

    def recognize_face(self, embedding):
        if len(self.known_names) == 0:
            return "Unknown", 0.0
            
        # Vectorized cosine similarity calculation across all faces simultaneously
        sims = cosine_similarity([embedding], self.known_embeddings_matrix)[0]
        max_idx = np.argmax(sims)
        max_similarity = sims[max_idx]
        
        if max_similarity < self.threshold:
            return "Unknown", float(max_similarity)
        return self.known_names[max_idx], float(max_similarity)

    def load_known_faces(self):
        print(f"Loading known faces from '{self.faces_dir}'...")
        if not os.path.exists(self.faces_dir):
            print(f"Error: Directory '{self.faces_dir}' not found.")
            return

        for name in os.listdir(self.faces_dir):
            person_dir = os.path.join(self.faces_dir, name)
            if not os.path.isdir(person_dir):
                continue
                
            person_embeddings = []
            print(f"Processing faces for: {name}")
            for filename in os.listdir(person_dir):
                if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img_path = os.path.join(person_dir, filename)
                    img = cv2.imread(img_path)
                    if img is None:
                        continue
                    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    faces = self.detector.detect_faces(rgb)
                    if faces:
                        face = self.extract_face(rgb, faces[0]['box'])
                        if face is not None:
                            emb = self.get_embedding(face)
                            person_embeddings.append(emb)
            
            if person_embeddings:
                avg_emb = np.mean(person_embeddings, axis=0)
                self.known_names.append(name)
                self.known_embeddings.append(avg_emb)
                print(f"  - Loaded {len(person_embeddings)} images for {name}")
            else:
                print(f"  - No faces found for {name}")

class VLCStreamer:
    def __init__(self, rtsp_url, width=1280, height=720):
        self.rtsp_url = rtsp_url
        self.width = width
        self.height = height
        
        self.frame_buffer = np.zeros((self.height, self.width, 4), dtype=np.uint8)
        self.pixel_buffer = (ctypes.c_uint8 * (self.height * self.width * 4))()
        
        self.frame_received = False
        
        # Thread safety lock for the frame buffer
        self.buffer_lock = threading.Lock()
        
        self.lock_fn = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))(self.lock_cb)
        self.unlock_fn = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))(self.unlock_cb)
        self.display_fn = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p)(self.display_cb)

        self.instance = vlc.Instance('--no-xlib', '--quiet')
        self.media = self.instance.media_new(self.rtsp_url)
        self.media.add_option(':rtsp-tcp')
        self.player = self.instance.media_player_new()
        self.player.set_media(self.media)
        self.player.video_set_callbacks(self.lock_fn, self.unlock_fn, self.display_fn, None)
        self.player.video_set_format("RV32", self.width, self.height, self.width * 4)

    def lock_cb(self, opaque, planes):
        planes[0] = ctypes.cast(self.pixel_buffer, ctypes.c_void_p)
        return None

    def unlock_cb(self, opaque, picture, planes):
        pass

    def display_cb(self, opaque, picture):
        arr = np.frombuffer(self.pixel_buffer, dtype=np.uint8).reshape((self.height, self.width, 4))
        # Critical Lock: Prevent screen-tearing by locking during memory copy
        with self.buffer_lock:
            np.copyto(self.frame_buffer, arr)
            self.frame_received = True

    def start(self):
        print("Connecting to RTSP stream via VLC...")
        self.player.play()
        time.sleep(3)
        if self.player.get_state() == vlc.State.Error:
            print("Error: VLC could not connect to stream.")
            return False
        print("Connected!")
        return True
        
    def stop(self):
        self.player.stop()

    def get_frame(self):
        # Prevent simultaneous read while VLC callback is writing
        with self.buffer_lock:
            if not self.frame_received:
                return None
            return cv2.cvtColor(self.frame_buffer, cv2.COLOR_BGRA2BGR)

class FaceRecognitionApp:
    def __init__(self, streamer, pipeline, process_every_n=3):
        self.streamer = streamer
        self.pipeline = pipeline
        self.process_every_n = process_every_n
        
        self.latest_results = []
        self.results_lock = threading.Lock()
        
        self.frame_to_process = None
        # threading.Event replaces CPU-intensive busy loops
        self.frame_event = threading.Event()
        self.running = True
        
        self.worker_thread = threading.Thread(target=self.recognition_worker, daemon=True)

    def recognition_worker(self):
        while self.running:
            # Thread sleeps entirely until event is set (0% CPU usage while waiting)
            self.frame_event.wait()
            if not self.running:
                break
                
            rgb = self.frame_to_process
            self.frame_event.clear()
            
            if rgb is None:
                continue

            small = cv2.resize(rgb, (0, 0), fx=self.pipeline.detect_scale, fy=self.pipeline.detect_scale)
            faces = self.pipeline.detector.detect_faces(small)

            results = []
            for face_data in faces:
                sx, sy, sw, sh = face_data['box']
                x = int(sx / self.pipeline.detect_scale)
                y = int(sy / self.pipeline.detect_scale)
                w = int(sw / self.pipeline.detect_scale)
                h = int(sh / self.pipeline.detect_scale)

                face_crop = self.pipeline.extract_face(rgb, (x, y, w, h))
                if face_crop is None:
                    continue
                embedding = self.pipeline.get_embedding(face_crop)
                name, similarity = self.pipeline.recognize_face(embedding)
                results.append((x, y, w, h, name, similarity))

            with self.results_lock:
                self.latest_results = results

    def run(self):
        if not self.streamer.start():
            return

        print("Starting face recognition display...")
        self.worker_thread.start()
        frame_count = 0

        print("Waiting for first video frame from VLC... (this can take up to 15 seconds)")
        
        try:
            waiting_time = 0
            while True:
                bgr = self.streamer.get_frame()
                if bgr is None:
                    time.sleep(0.01)
                    waiting_time += 0.01
                    if int(waiting_time) > 0 and int(waiting_time * 100) % 500 == 0:
                        print(f"Still waiting for VLC frame... ({int(waiting_time)}s)")
                        # VLC error check
                        if self.streamer.player.get_state() in [vlc.State.Error, vlc.State.Ended]:
                            print(f"VLC Player Error or Ended state: {self.streamer.player.get_state()}")
                            break
                    cv2.waitKey(1)
                    continue

                if frame_count == 0:
                    print("First frame received! Starting real-time display.")

                frame_count += 1

                # Send frame to worker if ready
                if frame_count % self.process_every_n == 0:
                    if not self.frame_event.is_set():
                        self.frame_to_process = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        self.frame_event.set()

                # Draw current bounding boxes
                with self.results_lock:
                    current_results = list(self.latest_results)

                for (x, y, w, h, name, similarity) in current_results:
                    color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                    cv2.rectangle(bgr, (x, y), (x+w, y+h), color, 2)
                    label = f"{name} ({similarity:.2f})"
                    cv2.putText(bgr, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

                cv2.imshow("Face Recognition - RTSP", bgr)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("Exiting...")
                    break
        finally:
            self.running = False
            self.frame_event.set()
            self.streamer.stop()
            cv2.destroyAllWindows()

def main():
    parser = argparse.ArgumentParser(description="Real-time Face Recognition via RTSP Stream")
    parser.add_argument("--rtsp", type=str, default="rtsp://admin:Cctv@2814@192.168.29.64:554/Streaming/Channels/101", help="RTSP URL")
    parser.add_argument("--faces-dir", type=str, default="faces", help="Faces directory")
    parser.add_argument("--threshold", type=float, default=0.6, help="Match threshold")
    parser.add_argument("--detect-scale", type=float, default=0.5, help="Scale factor for detection")
    parser.add_argument("--process-every", type=int, default=3, help="Process every N frames")
    parser.add_argument("--width", type=int, default=1280, help="Stream width")
    parser.add_argument("--height", type=int, default=720, help="Stream height")
    
    args = parser.parse_args()

    pipeline = FaceRecognitionPipeline(
        faces_dir=args.faces_dir,
        threshold=args.threshold,
        detect_scale=args.detect_scale
    )
    
    streamer = VLCStreamer(
        rtsp_url=args.rtsp,
        width=args.width,
        height=args.height
    )
    
    app = FaceRecognitionApp(
        streamer=streamer,
        pipeline=pipeline,
        process_every_n=args.process_every
    )
    
    app.run()

if __name__ == "__main__":
    main()