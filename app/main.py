from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from counting import BidirectionalCounter

MAX_BYTES = 25 * 1024 * 1024
MAX_SECONDS = 15

st.set_page_config(page_title="People Flow Counter", page_icon="🚶", layout="wide")
st.title("People Flow Counter")
st.caption("Upload an MP4, set a line, and count completed person crossings in both directions.")

uploaded = st.file_uploader("MP4 video (up to 15 seconds and 25 MB)", type=["mp4"])
if not uploaded:
    st.info("Choose an MP4 to preview it and configure the counting line.")
    st.stop()
if uploaded.size > MAX_BYTES:
    st.error("This file exceeds the 25 MB limit.")
    st.stop()

raw = uploaded.getvalue()
if b"ftyp" not in raw[:64]:
    st.error("The file does not appear to be a valid MP4. Please choose an MP4 video.")
    st.stop()

with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
    f.write(raw)
    input_path = f.name

cap = cv2.VideoCapture(input_path)
if not cap.isOpened():
    st.error("Could not open this video. Try re-exporting it as a standard H.264 MP4.")
    os.unlink(input_path)
    st.stop()
fps = cap.get(cv2.CAP_PROP_FPS) or 0
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
duration = frame_count / fps if fps > 0 else 0
ok, preview = cap.read()
cap.release()
if not ok or duration <= 0:
    st.error("The video has no readable frames or a valid frame rate.")
    os.unlink(input_path)
    st.stop()
if duration > MAX_SECONDS:
    st.error(f"This clip is {duration:.1f} seconds long. The limit is 15 seconds.")
    os.unlink(input_path)
    st.stop()

height, width = preview.shape[:2]
st.caption(f"{width} × {height} px · {duration:.1f} sec · {fps:.1f} FPS")
preview_col, setup_col = st.columns([1.4, 1])
with preview_col:
    st.image(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB), caption="First frame", use_container_width=True)
with setup_col:
    st.subheader("Counting line")
    st.write("Enter line endpoints as percentages of the video width and height.")
    x1 = st.slider("Point A · x (%)", 0, 100, 50)
    y1 = st.slider("Point A · y (%)", 0, 100, 0)
    x2 = st.slider("Point B · x (%)", 0, 100, 50)
    y2 = st.slider("Point B · y (%)", 0, 100, 100)
    entry_from = st.selectbox("Entry direction", ["Positive side → Negative side", "Negative side → Positive side"],
                              help="Positive/negative are set by the order of Point A and Point B.")
    st.caption("Move the sliders so the line crosses the entrance or exit. Footpoints (box bottom centers) are tracked.")
    inference_stride = st.selectbox(
        "Inference sampling",
        [1, 2, 3],
        index=1,
        format_func=lambda n: {
            1: "Every frame · most detail, highest CPU",
            2: "Every 2nd frame · balanced (recommended)",
            3: "Every 3rd frame · lowest CPU, may miss fast crossings",
        }[n],
    )

if (x1, y1) == (x2, y2):
    st.error("Choose two different points for the counting line.")
    os.unlink(input_path)
    st.stop()

line_a = (x1 / 100 * width, y1 / 100 * height)
line_b = (x2 / 100 * width, y2 / 100 * height)
direction = 1 if entry_from.startswith("Positive") else -1
line_preview = preview.copy()
cv2.line(line_preview, tuple(map(round, line_a)), tuple(map(round, line_b)), (0, 220, 255), 3)
st.image(cv2.cvtColor(line_preview, cv2.COLOR_BGR2RGB), caption="Line preview", use_container_width=True)

if not st.button("Process video", type="primary"):
    os.unlink(input_path)
    st.stop()

try:
    from ultralytics import YOLO
except ImportError:
    st.error("Inference dependencies are missing. Install requirements.txt and restart the app.")
    os.unlink(input_path)
    st.stop()

model_name = os.getenv("YOLO_MODEL", "yolo11n.pt")
try:
    model = YOLO(model_name)  # Fresh tracker state for each uploaded clip.
except Exception as exc:
    os.unlink(input_path)
    st.error(f"Could not load the YOLO model ({model_name}). Check model download access and dependencies. Details: {exc}")
    st.stop()
counter = BidirectionalCounter(
    line_a,
    line_b,
    entry_from=direction,
    max_missed=max(1, round(1.5 * fps / inference_stride)),
)
progress = st.progress(0, text="Loading video…")
status = st.empty()
counts = st.empty()
events = []
started = time.perf_counter()
cap = cv2.VideoCapture(input_path)
writer_path = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
output_fps = max(1.0, fps / inference_stride)
writer = cv2.VideoWriter(writer_path, fourcc, output_fps, (width, height))
if not writer.isOpened():
    cap.release()
    os.unlink(input_path)
    st.error("Could not create the annotated video. Check available disk space and codecs.")
    st.stop()

frame_number = 0
processed_frames = 0
progress_interval = max(1, round(fps / inference_stride))
inference_error = None
try:
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        current_frame = frame_number
        frame_number += 1
        if current_frame % inference_stride:
            continue
        result = model.track(frame, persist=True, tracker="bytetrack.yaml", classes=[0],
                             conf=0.25, verbose=False)[0]
        observations = []
        if result.boxes is not None and result.boxes.id is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            ids = result.boxes.id.int().cpu().tolist()
            for box, track_id in zip(boxes, ids):
                x1b, y1b, x2b, y2b = box
                observations.append((track_id, ((x1b + x2b) / 2, y2b)))
        for event in counter.update(observations):
            event["time_sec"] = current_frame / fps
            events.append(event)

        annotated = frame.copy()
        cv2.line(annotated, tuple(map(round, line_a)), tuple(map(round, line_b)), (0, 220, 255), 3)
        if result.boxes is not None and result.boxes.id is not None:
            for box, track_id in zip(boxes, ids):
                x1b, y1b, x2b, y2b = map(int, box)
                cv2.rectangle(annotated, (x1b, y1b), (x2b, y2b), (50, 220, 90), 2)
                cv2.putText(annotated, f"ID {track_id}", (x1b, max(20, y1b - 7)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50, 220, 90), 2)
        cv2.rectangle(annotated, (10, 10), (300, 78), (15, 20, 30), -1)
        cv2.putText(annotated, f"IN {counter.in_count}   OUT {counter.out_count}", (20, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(annotated, f"{current_frame / fps:.1f}s", (20, 64),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
        writer.write(annotated)
        processed_frames += 1
        if processed_frames % progress_interval == 0 or processed_frames == 1:
            progress.progress(min(frame_number / frame_count, 1.0),
                              text=f"Inference frame {frame_number}/{frame_count} · sampling every {inference_stride}")
            status.caption(f"Elapsed: {time.perf_counter() - started:.1f}s")
            counts.metric("IN / OUT", f"{counter.in_count} / {counter.out_count}")
except Exception as exc:
    inference_error = exc
finally:
    cap.release()
    writer.release()
    os.unlink(input_path)

if inference_error is not None:
    try:
        os.unlink(writer_path)
    except OSError:
        pass
    st.error(f"Video processing failed: {inference_error}")
    st.stop()

elapsed = time.perf_counter() - started
progress.progress(1.0, text="Processing complete")
st.success(
    f"Ran inference on {processed_frames}/{frame_number} frames in {elapsed:.1f} seconds "
    f"on {('CUDA GPU' if __import__('torch').cuda.is_available() else 'CPU')}. "
    f"Annotated playback: {output_fps:.1f} FPS."
)
st.subheader("Annotated video")
st.video(writer_path)
with open(writer_path, "rb") as f:
    st.download_button("Download annotated MP4", f, "people-counted.mp4", "video/mp4")
st.subheader("Final totals")
c1, c2 = st.columns(2)
c1.metric("IN", counter.in_count)
c2.metric("OUT", counter.out_count)
if events:
    import csv
    import io
    csv_buffer = io.StringIO()
    csv_writer = csv.DictWriter(csv_buffer, fieldnames=["time_sec", "track_id", "direction"])
    csv_writer.writeheader()
    csv_writer.writerows(events)
    st.download_button("Download crossing events CSV", csv_buffer.getvalue(),
                       "crossing-events.csv", "text/csv")
else:
    st.info("No completed crossings were detected.")
try:
    os.unlink(writer_path)
except OSError:
    pass
