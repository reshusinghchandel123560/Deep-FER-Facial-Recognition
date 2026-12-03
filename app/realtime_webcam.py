"""Real-time emotion recognition from a webcam or a video file.

Run from the project root:
    python app/realtime_webcam.py                      # default webcam, press 'q' to quit
    python app/realtime_webcam.py --camera 1           # another camera
    python app/realtime_webcam.py --video clip.mp4     # video file instead of a camera
    python app/realtime_webcam.py --video clip.mp4 --output out.mp4 --no-display   # headless
"""
import argparse
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import CLASSES                                   # noqa: E402
from src.predict import (COLORS, detect_faces, load_model,        # noqa: E402
                         predict_faces)


def process_frame(frame, model, history):
    """Annotate one BGR frame in place and return it.

    The largest face is classified; its probabilities are averaged over the frames kept in
    `history` (a deque) to reduce flicker. Returns (frame, label or None).
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    boxes = detect_faces(gray)
    if not boxes:
        history.clear()
        return frame, None
    x, y, w, h = max(boxes, key=lambda b: b[2] * b[3])
    history.append(predict_faces(model, [gray[y:y + h, x:x + w]])[0])
    p = np.mean(history, axis=0)
    label = CLASSES[int(p.argmax())]
    cv2.rectangle(frame, (x, y), (x + w, y + h), COLORS[label], 2)
    cv2.putText(frame, f"{label} {p.max() * 100:.0f}%", (x, max(20, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLORS[label], 2, cv2.LINE_AA)
    for i, (c, v) in enumerate(zip(CLASSES, p)):                  # probability bars
        cv2.rectangle(frame, (10, 20 + i * 22), (10 + int(v * 150), 34 + i * 22),
                      COLORS[c], -1)
        cv2.putText(frame, c, (170, 33 + i * 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return frame, label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video", help="path to a video file (instead of a camera)")
    ap.add_argument("--output", help="write the annotated video to this file")
    ap.add_argument("--no-display", action="store_true", help="do not open a window")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = no limit)")
    ap.add_argument("--smooth", type=int, default=5,
                    help="average predictions over the last N frames")
    args = ap.parse_args()

    model = load_model()
    cap = cv2.VideoCapture(args.video if args.video else args.camera)
    if not cap.isOpened():
        sys.exit(f"Could not open {'video ' + args.video if args.video else 'camera ' + str(args.camera)}")
    history, writer, n = deque(maxlen=args.smooth), None, 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame, _ = process_frame(frame, model, history)
        n += 1
        if args.output:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"),
                                         cap.get(cv2.CAP_PROP_FPS) or 25, (w, h))
            writer.write(frame)
        if not args.no_display:
            cv2.imshow("DeepFER - press q to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        if args.max_frames and n >= args.max_frames:
            break
    cap.release()
    if writer is not None:
        writer.release()
    if not args.no_display:
        cv2.destroyAllWindows()
    print(f"Processed {n} frames.")


if __name__ == "__main__":
    main()
