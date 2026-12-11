from __future__ import annotations

import base64
import json
import os
import re
from pathlib import Path
import cv2
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

try:
    import google.generativeai as genai
    _GENAI_AVAILABLE = True
except ImportError:
    _GENAI_AVAILABLE = False

try:
    from db.models import VideoRecord
    from db.session import get_db
    from search.retriever import HybridRetriever
    from tracking.reid import CrossCameraReIDMatcher
except ModuleNotFoundError:
    from backend.db.models import VideoRecord
    from backend.db.session import get_db
    from backend.search.retriever import HybridRetriever
    from backend.tracking.reid import CrossCameraReIDMatcher

router = APIRouter(prefix="/api/v1", tags=["search"])
retriever = HybridRetriever()
reid_matcher = CrossCameraReIDMatcher()


class SearchQueryRequest(BaseModel):
    query: str
    video_id: str | None = None


class YouTubeSearchRequest(BaseModel):
    youtube_url: str
    query: str


class LocalVideoGeminiRequest(BaseModel):
    query: str


def _extract_timestamped_frames(video_path: Path, max_frames: int = 24) -> list:
    """Sample evenly spaced frames from a local video with explicit timestamp labels for Gemini."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total_frames <= 0:
        cap.release()
        return []

    step = max(1, total_frames // max_frames)
    parts: list = []
    idx = 0
    while idx < total_frames and len(parts) < max_frames * 2:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        # Resize to <= 640px wide for fast, token-efficient multimodal analysis
        h, w = frame.shape[:2]
        if w > 640:
            scale = 640.0 / w
            frame = cv2.resize(frame, (640, max(1, int(h * scale))))
        ok_jpg, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok_jpg:
            sec = round(idx / fps, 1)
            parts.append(f"[Timestamp: {sec}s]")
            parts.append({"mime_type": "image/jpeg", "data": base64.b64encode(buf.tobytes()).decode("ascii")})
        idx += step
    cap.release()
    return parts


def _get_gemini_keys() -> list[str]:
    keys: list[str] = []
    for env_name in ("GEMINI_API_KEY", "GEMINI_API_KEY_FALLBACK"):
        val = (os.environ.get(env_name) or "").strip()
        if val and val not in keys:
            keys.append(val)
    return keys


def _run_gemini_video_query(video_parts, query_text: str) -> list[dict]:
    """Send video parts (YouTube URI or timestamped frames) to Gemini with key fallback and parse JSON timestamps."""
    prompt = (
        f"Analyze this video / timestamped video frames and find every timestamp range matching the query: \"{query_text.strip()}\".\n"
        "Return ONLY a valid JSON array of objects with these exact keys:\n"
        '[{"start_time_sec": <number>, "end_time_sec": <number>, "label": "<short title>", '
        '"description": "<what happens in this segment>", "confidence": <0.0-1.0>}]\n'
        "If nothing in the video matches the query, return []."
    )

    keys = _get_gemini_keys()
    if not keys:
        raise HTTPException(status_code=400, detail="Gemini API key is not configured.")

    content = (list(video_parts) if isinstance(video_parts, list) else [video_parts]) + [prompt]
    last_err = None
    raw_text = ""
    for gkey in keys:
        if raw_text:
            break
        genai.configure(api_key=gkey)
        for model_name in ("gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-flash-latest"):
            try:
                model = genai.GenerativeModel(model_name)
                response = model.generate_content(content)
                raw_text = (response.text or "").strip()
                break
            except Exception as err:
                last_err = err
                continue

    if not raw_text and last_err is not None:
        raise HTTPException(status_code=502, detail=f"Gemini video analysis failed: {last_err}")

    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, list) else []
    except Exception:
        return []


def _extract_youtube_id(url: str) -> str | None:
    patterns = [
        r"(?:youtube\.com/watch\?v=|youtu\.be/|youtube\.com/shorts/|youtube\.com/embed/)([A-Za-z0-9_-]{11})",
    ]
    for pat in patterns:
        m = re.search(pat, url.strip())
        if m:
            return m.group(1)
    return None


@router.post("/search/youtube")
def search_youtube_video(req: YouTubeSearchRequest):
    """Direct semantic timestamp search on a public YouTube video using Gemini API (no download)."""
    yt_id = _extract_youtube_id(req.youtube_url)
    if not yt_id:
        raise HTTPException(status_code=400, detail="Invalid YouTube URL. Please provide a valid youtube.com or youtu.be link.")

    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Search query cannot be empty.")

    if not _get_gemini_keys():
        raise HTTPException(status_code=400, detail="Gemini API key is not configured. Please connect your Gemini key first.")

    if not _GENAI_AVAILABLE:
        raise HTTPException(status_code=500, detail="google-generativeai SDK is not installed on the backend.")

    canonical_url = f"https://www.youtube.com/watch?v={yt_id}"
    parsed = _run_gemini_video_query(
        {"file_data": {"file_uri": canonical_url, "mime_type": "video/mp4"}},
        req.query,
    )

    results = []
    for idx, item in enumerate(parsed):
        if not isinstance(item, dict):
            continue
        start_s = float(item.get("start_time_sec", 0.0) or 0.0)
        end_s = float(item.get("end_time_sec", start_s + 5.0) or (start_s + 5.0))
        results.append(
            {
                "id": f"yt-{yt_id}-{idx}",
                "youtube_video_id": yt_id,
                "start_time_sec": round(max(0.0, start_s), 2),
                "end_time_sec": round(max(start_s, end_s), 2),
                "label": str(item.get("label") or "Matched Segment"),
                "description": str(item.get("description") or ""),
                "confidence": round(float(item.get("confidence", 0.85) or 0.85), 3),
                "embed_url": f"https://www.youtube.com/embed/{yt_id}?start={int(start_s)}&autoplay=1",
            }
        )

    return {
        "youtube_url": req.youtube_url.strip(),
        "youtube_video_id": yt_id,
        "query": req.query.strip(),
        "results_count": len(results),
        "results": results,
    }


@router.post("/search/video/{video_id}")
def search_local_video_with_gemini(
    video_id: str,
    req: LocalVideoGeminiRequest,
    db: Session = Depends(get_db),
):
    """Deep semantic timestamp search on an uploaded local video via Gemini File API (preserves YOLO overlays)."""
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Search query cannot be empty.")

    if not _get_gemini_keys():
        raise HTTPException(status_code=400, detail="Gemini API key is not configured.")
    if not _GENAI_AVAILABLE:
        raise HTTPException(status_code=500, detail="google-generativeai SDK is not installed.")

    video = db.query(VideoRecord).filter(VideoRecord.id == video_id).first()
    if not video:
        raise HTTPException(status_code=404, detail="Video record not found.")

    video_path = Path(video.filepath)
    if not video_path.is_file():
        alt_path = Path(__file__).resolve().parents[3] / "videos" / "input" / video_path.name
        if alt_path.is_file():
            video_path = alt_path
        else:
            raise HTTPException(status_code=404, detail=f"Video file missing on disk: '{video.filepath}'")

    frame_parts = _extract_timestamped_frames(video_path, max_frames=24)
    if not frame_parts:
        raise HTTPException(status_code=400, detail="Could not extract video frames for Gemini analysis.")

    parsed = _run_gemini_video_query(frame_parts, req.query)

    results = []
    for idx, item in enumerate(parsed):
        if not isinstance(item, dict):
            continue
        start_s = float(item.get("start_time_sec", 0.0) or 0.0)
        end_s = float(item.get("end_time_sec", start_s + 5.0) or (start_s + 5.0))
        results.append(
            {
                "event_id": f"gemini-{video_id[:8]}-{idx}",
                "video_id": video.id,
                "video_filename": video.filename,
                "track_id": idx + 1,
                "class_name": str(item.get("label") or "GEMINI_MATCH"),
                "event_type": "GEMINI_SEMANTIC_MATCH",
                "start_time_sec": round(max(0.0, start_s), 2),
                "end_time_sec": round(max(start_s, end_s), 2),
                "duration_sec": round(max(0.0, end_s - start_s), 2),
                "confidence": round(float(item.get("confidence", 0.88) or 0.88), 4),
                "details": str(item.get("description") or item.get("label") or ""),
                "score": 10.0 - idx * 0.1,
                "similarity": round(float(item.get("confidence", 0.88) or 0.88), 4),
                "clip_url": None,
                "video_url": f"/api/v1/videos/{video.id}/stream",
                "video_width": video.width or 1920,
                "video_height": video.height or 1080,
                "visual_attributes": ["gemini_semantic"],
                "matched_attrs": ["gemini_semantic"],
                "trajectory": [],
            }
        )

    return {
        "video_id": video.id,
        "video_filename": video.filename,
        "query": req.query.strip(),
        "results_count": len(results),
        "results": results,
    }


@router.post("/search")
def search_footage(req: SearchQueryRequest, db: Session = Depends(get_db)):
    """Search processed CCTV footage using natural language queries."""
    results = retriever.search(db, req.query, video_id=req.video_id)
    return {
        "query": req.query,
        "results_count": len(results),
        "results": [r.to_dict() for r in results],
    }


@router.get("/tracks/{video_id}/{track_id}/journey")
def get_track_journey(video_id: str, track_id: int, db: Session = Depends(get_db)):
    """Retrieve multi-camera spatial journey for a target track using cross-camera ReID."""
    journey = reid_matcher.build_journey(db, video_id, track_id)
    return {
        "video_id": video_id,
        "track_id": track_id,
        "steps_count": len(journey),
        "journey": journey,
    }

