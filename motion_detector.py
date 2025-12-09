#!/usr/bin/env python3
"""
Simple motion detection script using the computer's default camera.

Dependencies: OpenCV (cv2).

Run this script from a terminal and press 'q' to quit. It prints a message when
motion is detected and outlines moving areas in the live feed.
"""

from __future__ import annotations

import argparse
import sys
import time

import cv2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect motion by comparing the live webcam frame to its background."
    )
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="Camera device index (default: 0).",
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=500,
        help="Ignore changes smaller than this contour area (default: 500).",
    )
    parser.add_argument(
        "--update-weight",
        type=float,
        default=0.2,
        help="Weight used when updating the background model (default: 0.2).",
    )
    parser.add_argument(
        "--display",
        action="store_true",
        help="Show live camera window with motion outlines (default: False).",
    )
    return parser.parse_args()


def alert_motion() -> None:
    """Run whenever motion is detected."""
    print("Motion detected!")


def run_motion_detector(
    device_index: int, min_area: int, update_weight: float, display: bool
) -> None:
    capture = cv2.VideoCapture(device_index)
    if not capture.isOpened():
        print(f"Unable to open camera device {device_index}", file=sys.stderr)
        sys.exit(1)

    background = None

    try:
        while True:
            grabbed, frame = capture.read()
            if not grabbed:
                break

            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray_frame = cv2.GaussianBlur(gray_frame, (21, 21), 0)

            if background is None:
                background = gray_frame.copy().astype("float")
                continue

            cv2.accumulateWeighted(gray_frame, background, update_weight)
            background_frame = cv2.convertScaleAbs(background)
            frame_delta = cv2.absdiff(gray_frame, background_frame)
            threshold = cv2.threshold(frame_delta, 25, 255, cv2.THRESH_BINARY)[1]
            threshold = cv2.dilate(threshold, None, iterations=2)

            contours, _ = cv2.findContours(
                threshold.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            motion_detected = False
            for contour in contours:
                if cv2.contourArea(contour) < min_area:
                    continue

                motion_detected = True
                if display:
                    (x, y, w, h) = cv2.boundingRect(contour)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            if motion_detected:
                alert_motion()

            if display:
                cv2.imshow("Motion Detector", frame)
                cv2.imshow("Threshold", threshold)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

    except KeyboardInterrupt:
        print("\nInterrupted by user. Shutting down.")
    finally:
        capture.release()
        if display:
            cv2.destroyAllWindows()


def main() -> None:
    args = parse_args()
    run_motion_detector(
        device_index=args.device,
        min_area=args.min_area,
        update_weight=args.update_weight,
        display=args.display,
    )


if __name__ == "__main__":
    main()

