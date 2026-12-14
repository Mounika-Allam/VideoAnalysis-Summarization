import math
from functools import lru_cache

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModelForVideoClassification,
    pipeline,
)

VIDEOMAE_MODEL = "MCG-NJU/videomae-base-finetuned-kinetics"
BLIP_MODEL = "Salesforce/blip-image-captioning-base"
NUM_FRAMES = 16


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@lru_cache(maxsize=1)
def load_videomae():
    device = get_device()
    processor = AutoImageProcessor.from_pretrained(VIDEOMAE_MODEL)
    model = AutoModelForVideoClassification.from_pretrained(VIDEOMAE_MODEL)
    model.to(device)
    model.eval()
    return processor, model, device


@lru_cache(maxsize=1)
def load_captioner():
    device_id = 0 if torch.cuda.is_available() else -1
    return pipeline(
        "image-to-text",
        model=BLIP_MODEL,
        device=device_id,
    )


def get_video_info(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Could not open this video. Try an MP4 video.")
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()

    if not fps or fps <= 0 or frame_count <= 0:
        raise RuntimeError("Could not read video duration or frame rate.")
    return {
        "fps": fps,
        "frame_count": int(frame_count),
        "duration": frame_count / fps,
        "width": int(width),
        "height": int(height),
    }


def extract_clip_frames(video_path, start_sec, end_sec, num_frames=NUM_FRAMES):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Unable to reopen video for frame extraction.")

    timestamps = np.linspace(start_sec, max(start_sec, end_sec - 0.05), num_frames)
    frames = []
    for timestamp in timestamps:
        cap.set(cv2.CAP_PROP_POS_MSEC, float(timestamp * 1000))
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(Image.fromarray(frame))
    cap.release()

    if not frames:
        raise RuntimeError("No frames could be extracted from the video.")

    # VideoMAE expects a fixed number of frames.
    while len(frames) < num_frames:
        frames.append(frames[-1].copy())
    return frames[:num_frames]


def classify_clip(frames, processor, model, device):
    inputs = processor(videos=[frames], return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.inference_mode():
        logits = model(**inputs).logits
        probabilities = torch.softmax(logits, dim=-1)[0]
        top = torch.topk(probabilities, k=min(3, probabilities.numel()))

    id2label = model.config.id2label
    predictions = []
    for score, index in zip(top.values.tolist(), top.indices.tolist()):
        predictions.append({
            "label": id2label[int(index)],
            "score": float(score),
        })
    return predictions


def caption_frame(frame, captioner):
    result = captioner(frame, max_new_tokens=45)
    if result and isinstance(result, list):
        return result[0].get("generated_text", "").strip()
    return "No description generated."


def make_summary(events):
    if not events:
        return "No events could be identified."

    lines = []
    for event in events:
        activity = event["activity"]
        caption = event["caption"]
        lines.append(
            f"At {event['start']:.1f}–{event['end']:.1f} seconds, "
            f"the video appears to show {activity.lower()}. "
            f"The representative frame is described as: {caption}"
        )
    return " ".join(lines)


def analyze_video(video_path, segment_seconds=8, max_segments=8, progress_callback=None):
    info = get_video_info(video_path)
    duration = info["duration"]

    # Divide the video into chronological segments. For long videos, sample
    # evenly spaced segments so analysis remains manageable.
    total_segments = max(1, math.ceil(duration / segment_seconds))
    if total_segments > max_segments:
        indices = np.linspace(0, total_segments - 1, max_segments, dtype=int)
        segment_indices = sorted(set(indices.tolist()))
    else:
        segment_indices = list(range(total_segments))

    processor, model, device = load_videomae()
    captioner = load_captioner()

    events = []
    for position, segment_index in enumerate(segment_indices):
        start = segment_index * segment_seconds
        end = min(duration, start + segment_seconds)
        frames = extract_clip_frames(video_path, start, end)

        predictions = classify_clip(frames, processor, model, device)
        # Use a middle frame for a concise natural-language description.
        caption = caption_frame(frames[len(frames) // 2], captioner)

        events.append({
            "start": round(float(start), 2),
            "end": round(float(end), 2),
            "activity": predictions[0]["label"],
            "confidence": round(predictions[0]["score"], 4),
            "alternatives": predictions[1:],
            "caption": caption or "No description generated.",
        })

        if progress_callback:
            progress_callback((position + 1) / len(segment_indices))

    return {
        "duration": round(float(duration), 2),
        "video_info": info,
        "events": events,
        "summary": make_summary(events),
        "device": str(device),
    }
