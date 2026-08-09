"""
Synthetic Video Generator for testing Object Detection and Tracking.
Generates 'demo_sample.mp4' with moving colored objects (cars/balls/boxes).
"""

import cv2
import numpy as np
import os


def create_demo_video(filename="demo_sample.mp4", duration_sec=10, fps=30, width=640, height=480):
    print(f"[+] Generating synthetic test video: {filename}...")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(filename, fourcc, fps, (width, height))

    total_frames = duration_sec * fps

    # Define moving objects with trajectories
    objects = [
        {"id": 1, "color": (50, 50, 220), "size": (60, 40), "pos": [50, 100], "vel": [3, 1], "name": "car"},
        {"id": 2, "color": (50, 200, 50), "size": (50, 50), "pos": [500, 300], "vel": [-2, -2], "name": "box"},
        {"id": 3, "color": (220, 150, 50), "size": (70, 45), "pos": [100, 380], "vel": [4, -1], "name": "bus"},
    ]

    for f in range(total_frames):
        # Draw background
        frame = np.ones((height, width, 3), dtype=np.uint8) * 230
        
        # Add road grid lines
        cv2.line(frame, (0, 200), (width, 200), (180, 180, 180), 2)
        cv2.line(frame, (0, 350), (width, 350), (180, 180, 180), 2)
        for x in range(0, width, 40):
            cv2.line(frame, (x, 275), (x + 20, 275), (255, 255, 255), 3)

        # Update and draw objects
        for obj in objects:
            x, y = obj["pos"]
            w, h = obj["size"]

            # Bounce off walls
            if x + w >= width or x <= 0:
                obj["vel"][0] *= -1
            if y + h >= height or y <= 0:
                obj["vel"][1] *= -1

            obj["pos"][0] += obj["vel"][0]
            obj["pos"][1] += obj["vel"][1]

            px, py = int(obj["pos"][0]), int(obj["pos"][1])

            # Draw filled rectangle for body
            cv2.rectangle(frame, (px, py), (px + w, py + h), obj["color"], -1)
            cv2.rectangle(frame, (px, py), (px + w, py + h), (0, 0, 0), 2)
            
            # Wheels or accents
            cv2.circle(frame, (px + 12, py + h), 6, (30, 30, 30), -1)
            cv2.circle(frame, (px + w - 12, py + h), 6, (30, 30, 30), -1)

            # Label on object
            cv2.putText(frame, obj["name"], (px + 5, py + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        # Write frame
        out.write(frame)

    out.release()
    print(f"[OK] Created {filename} ({total_frames} frames, {width}x{height} @ {fps}fps)")
    return filename


if __name__ == "__main__":
    create_demo_video()
