"""
Core Detector and Tracker Application Engine using OpenCV, YOLO, and SORT/ByteTrack.
"""

import time
import os
import cv2
import numpy as np
from ultralytics import YOLO
from sort_tracker import Sort


def get_color_for_id(track_id):
    """
    Generates a deterministic, vibrant BGR color for a given track ID.
    """
    np.random.seed(int(track_id) * 37 % 10000)
    color = np.random.randint(50, 255, size=3).tolist()
    return (int(color[0]), int(color[1]), int(color[2]))


class ObjectTrackerApp:
    def __init__(
        self,
        source=0,
        model_name="yolov8n.pt",
        tracker_type="sort",
        conf_thresh=0.35,
        save_output=False,
        output_filename="output.mp4",
        headless=False
    ):
        """
        Initializes the detection and tracking pipeline.
        :param source: 0 for webcam, path string for video file, or 'demo'.
        :param model_name: YOLO model file or pretrained checkpoint name.
        :param tracker_type: 'sort' or 'bytetrack'.
        :param conf_thresh: Confidence threshold for object detection.
        :param save_output: Boolean whether to record video to output file.
        :param output_filename: Filename for saved output video.
        :param headless: If True, skip cv2.imshow (for automated testing / CLI background execution).
        """
        self.source_arg = source
        self.model_name = model_name
        self.tracker_type = tracker_type.lower()
        self.conf_thresh = conf_thresh
        self.save_output = save_output
        self.output_filename = output_filename
        self.headless = headless

        # Handle 'demo' source
        if str(source).lower() == "demo":
            from generate_demo import create_demo_video
            demo_path = "demo_sample.mp4"
            if not os.path.exists(demo_path):
                create_demo_video(demo_path)
            self.source = demo_path
        elif str(source).isdigit():
            self.source = int(source)
        else:
            self.source = source

        print(f"[+] Loading YOLO model ({self.model_name})...")
        self.model = YOLO(self.model_name)
        self.class_names = self.model.names

        # Initialize SORT tracker if requested
        if self.tracker_type == "sort":
            self.sort_tracker = Sort(max_age=30, min_hits=2, iou_threshold=0.3)
        else:
            self.sort_tracker = None

        self.cap = None
        self.writer = None
        self.paused = False

    def setup_video_stream(self):
        """
        Opens OpenCV VideoCapture stream.
        """
        print(f"[+] Opening video input source: {self.source}")
        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video input source: {self.source}")

        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0 or np.isnan(fps):
            fps = 30.0

        if self.save_output:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self.writer = cv2.VideoWriter(self.output_filename, fourcc, fps, (width, height))
            print(f"[+] Video writer initialized: {self.output_filename} ({width}x{height} @ {fps:.1f} FPS)")

        return width, height, fps

    def process_frame_sort(self, frame):
        """
        Runs YOLO detection + custom SORT tracking on frame.
        """
        results = self.model(frame, conf=self.conf_thresh, verbose=False)[0]

        dets = []
        if len(results.boxes) > 0:
            for box in results.boxes:
                xyxy = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu().numpy())
                cls_id = int(box.cls[0].cpu().numpy())
                dets.append([xyxy[0], xyxy[1], xyxy[2], xyxy[3], conf, cls_id])

        dets_arr = np.array(dets) if len(dets) > 0 else np.empty((0, 6))

        # Update SORT
        tracks = self.sort_tracker.update(dets_arr)
        return tracks

    def process_frame_bytetrack(self, frame):
        """
        Runs Ultralytics built-in ByteTrack/BoT-SORT tracker on frame.
        """
        results = self.model.track(
            frame,
            conf=self.conf_thresh,
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False
        )[0]

        tracks = []
        if results.boxes is not None and len(results.boxes) > 0:
            boxes = results.boxes
            for i in range(len(boxes)):
                xyxy = boxes.xyxy[i].cpu().numpy()
                conf = float(boxes.conf[i].cpu().numpy())
                cls_id = int(boxes.cls[i].cpu().numpy())
                track_id = int(boxes.id[i].cpu().numpy()) if boxes.id is not None else (i + 1)
                tracks.append([xyxy[0], xyxy[1], xyxy[2], xyxy[3], track_id, cls_id, conf])

        return np.array(tracks) if len(tracks) > 0 else np.empty((0, 7))

    def draw_annotations(self, frame, tracks, fps):
        """
        Draws bounding boxes, tracking labels, and real-time HUD info on frame.
        """
        active_count = len(tracks)

        for trk in tracks:
            x1, y1, x2, y2 = map(int, trk[:4])
            track_id = int(trk[4])
            cls_id = int(trk[5])
            conf = float(trk[6])

            cls_name = self.class_names.get(cls_id, f"cls_{cls_id}")
            color = get_color_for_id(track_id)

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Draw label tag background
            label = f"ID:{track_id} | {cls_name} {conf:.2f}"
            (text_w, text_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            
            tag_y1 = max(0, y1 - text_h - 8)
            tag_y2 = max(text_h + 8, y1)
            cv2.rectangle(frame, (x1, tag_y1), (x1 + text_w + 6, tag_y2), color, -1)

            # Draw label text
            cv2.putText(
                frame,
                label,
                (x1 + 3, tag_y2 - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            # Draw center point dot
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            cv2.circle(frame, (cx, cy), 3, color, -1)

        # Draw Header HUD Overlay
        h, w = frame.shape[:2]
        hud_bg = np.zeros((45, w, 3), dtype=np.uint8)
        frame[0:45, 0:w] = cv2.addWeighted(frame[0:45, 0:w], 0.3, hud_bg, 0.7, 0)

        title = "REAL-TIME OBJECT DETECTION & TRACKING"
        hud_info = f"FPS: {fps:.1f} | Active Objects: {active_count} | Mode: {self.tracker_type.upper()}"

        cv2.putText(frame, title, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, hud_info, (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        # Footer hotkeys guide
        footer = "[Q] Quit | [P] Pause | [S] Save Screenshot | [T] Toggle Tracker"
        cv2.putText(frame, footer, (w - 380, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)

        return frame

    def run(self, max_frames=None):
        """
        Main video loop.
        :param max_frames: Optional frame limit for testing.
        """
        self.setup_video_stream()
        
        prev_time = time.time()
        fps = 0.0
        frame_idx = 0

        print("[+] Processing video stream... Press 'q' in the window to quit.")

        try:
            while self.cap.isOpened():
                if not self.paused:
                    ret, frame = self.cap.read()
                    if not ret:
                        print("[i] End of video stream reached.")
                        break

                    frame_idx += 1

                    # Detection and Tracking
                    if self.tracker_type == "sort":
                        tracks = self.process_frame_sort(frame)
                    else:
                        tracks = self.process_frame_bytetrack(frame)

                    # Calculate FPS
                    curr_time = time.time()
                    time_diff = curr_time - prev_time
                    prev_time = curr_time
                    if time_diff > 0:
                        fps = 0.9 * fps + 0.1 * (1.0 / time_diff) if fps > 0 else (1.0 / time_diff)

                    # Annotate frame
                    annotated_frame = self.draw_annotations(frame, tracks, fps)

                    # Record frame if enabled
                    if self.writer is not None:
                        self.writer.write(annotated_frame)

                    # Show frame in OpenCV window if not headless
                    if not self.headless:
                        cv2.imshow("Object Detection & Tracking", annotated_frame)
                        key = cv2.waitKey(1) & 0xFF
                        if key == ord('q'):
                            print("[i] Exit requested by user.")
                            break
                        elif key == ord('p'):
                            self.paused = not self.paused
                            print(f"[i] Stream {'paused' if self.paused else 'resumed'}.")
                        elif key == ord('s'):
                            snap_name = f"snapshot_frame_{frame_idx}.png"
                            cv2.imwrite(snap_name, annotated_frame)
                            print(f"[OK] Saved screenshot: {snap_name}")
                        elif key == ord('t'):
                            self.tracker_type = "bytetrack" if self.tracker_type == "sort" else "sort"
                            print(f"[i] Switched tracker mode to: {self.tracker_type.upper()}")

                    if max_frames and frame_idx >= max_frames:
                        print(f"[i] Reached specified maximum test frames ({max_frames}).")
                        break
                else:
                    if not self.headless:
                        key = cv2.waitKey(30) & 0xFF
                        if key == ord('p'):
                            self.paused = False
                        elif key == ord('q'):
                            break

        finally:
            self.cleanup()

    def cleanup(self):
        """
        Releases video capture and output writer resources.
        """
        if self.cap and self.cap.isOpened():
            self.cap.release()
        if self.writer:
            self.writer.release()
        if not self.headless:
            cv2.destroyAllWindows()
        print("[OK] Pipeline cleaned up successfully.")
