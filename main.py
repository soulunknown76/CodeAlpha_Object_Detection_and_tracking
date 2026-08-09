"""
Main Entry Point for Real-Time Object Detection and Tracking System.
"""

import argparse
import sys
from detector_tracker import ObjectTrackerApp


def parse_args():
    parser = argparse.ArgumentParser(
        description="Real-Time Object Detection & Tracking with OpenCV, YOLO & SORT/ByteTrack"
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Input video source: '0' for webcam, file path (e.g. 'video.mp4'), or 'demo' for synthetic test video."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="Ultralytics YOLO model checkpoint (default: 'yolov8n.pt')."
    )
    parser.add_argument(
        "--tracker",
        type=str,
        default="sort",
        choices=["sort", "bytetrack"],
        help="Tracking algorithm to use: 'sort' (custom Kalman+Hungarian) or 'bytetrack'."
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="Confidence threshold for object detection (default: 0.35)."
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save processed output video to disk ('output.mp4')."
    )
    parser.add_argument(
        "--output",
        type=str,
        default="output.mp4",
        help="Output video filename when --save is specified."
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without displaying OpenCV window (useful for background processing / automated CLI tests)."
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Limit execution to a maximum number of frames (useful for testing)."
    )

    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print("      REAL-TIME OBJECT DETECTION AND TRACKING PIPELINE       ")
    print("=" * 60)
    print(f" Source      : {args.source}")
    print(f" Model       : {args.model}")
    print(f" Tracker     : {args.tracker.upper()}")
    print(f" Confidence  : {args.conf}")
    print(f" Save Output : {args.save} ({args.output if args.save else 'N/A'})")
    print("=" * 60)

    try:
        app = ObjectTrackerApp(
            source=args.source,
            model_name=args.model,
            tracker_type=args.tracker,
            conf_thresh=args.conf,
            save_output=args.save,
            output_filename=args.output,
            headless=args.headless
        )
        app.run(max_frames=args.max_frames)
    except KeyboardInterrupt:
        print("\n[!] Stopped by user.")
    except Exception as e:
        print(f"\n[!] Error running tracking pipeline: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
