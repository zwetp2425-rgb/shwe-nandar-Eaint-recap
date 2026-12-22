import os
import re
import glob
import json
import uuid
import base64
import shutil
import asyncio
import subprocess
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta

import httpx
import yt_dlp
import edge_tts
from google import genai
from google.genai import types
from fastapi import FastAPI, HTTPException, Query, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

app = FastAPI(title="Shwe Nandar Eaint | Movie Recap Studio")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

NL = chr(10)
DOWNLOAD_DIR = "downloads"
UPLOAD_DIR = "uploads"
os.makedirs(DOWNLOAD_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)
app.mount("/downloads", StaticFiles(directory=DOWNLOAD_DIR), name="downloads")

JOBS: dict[str, dict] = {}

# 7 Languages Free Neural Voices (edge-tts)
LANG_VOICES = {
    "my": {
        "name": "Myanmar (Burmese Unicode)",
        "sample": "မင်္ဂလာပါ ရွှေနန္ဒာအိမ့် Studio မှ ကြိုဆိုပါတယ်",
        "voices": {
            "male_normal": ("my-MM-ThihaNeural", "+0Hz", "+0%"),
            "male_deep": ("my-MM-ThihaNeural", "-14Hz", "-4%"),
            "male_young": ("my-MM-ThihaNeural", "+12Hz", "+6%"),
            "female_normal": ("my-MM-NilarNeural", "+0Hz", "+0%"),
            "female_young": ("my-MM-NilarNeural", "+12Hz", "+5%"),
            "female_mature": ("my-MM-NilarNeural", "-10Hz", "-5%"),
            "child_high": ("my-MM-NilarNeural", "+24Hz", "+8%"),
        },
    },
    "en": {
        "name": "English",
        "sample": "Hello, welcome to Shwe Nandar Eaint Studio.",
        "voices": {
            "male_normal": ("en-US-AndrewMultilingualNeural", "+0Hz", "+0%"),
            "male_deep": ("en-US-BrianMultilingualNeural", "-8Hz", "-3%"),
            "male_young": ("en-US-GuyNeural", "+6Hz", "+4%"),
            "female_normal": ("en-US-EmmaMultilingualNeural", "+0Hz", "+0%"),
            "female_young": ("en-US-AvaMultilingualNeural", "+8Hz", "+4%"),
            "female_mature": ("en-US-JennyNeural", "-8Hz", "-4%"),
            "child_high": ("en-US-JennyNeural", "+22Hz", "+8%"),
        },
    },
    "ja": {
        "name": "Japanese",
        "sample": "こんにちは、映画の要約へようこそ。",
        "voices": {
            "male_normal": ("ja-JP-KeitaNeural", "+0Hz", "+0%"),
            "male_deep": ("ja-JP-KeitaNeural", "-14Hz", "-4%"),
            "male_young": ("ja-JP-KeitaNeural", "+12Hz", "+6%"),
            "female_normal": ("ja-JP-NanamiNeural", "+0Hz", "+0%"),
            "female_young": ("ja-JP-NanamiNeural", "+12Hz", "+5%"),
            "female_mature": ("ja-JP-NanamiNeural", "-10Hz", "-5%"),
            "child_high": ("ja-JP-NanamiNeural", "+24Hz", "+8%"),
        },
    },
    "km": {
        "name": "Khmer (Cambodian)",
        "sample": "សួស្តី សូមស្វាគមន៍មកកាន់ការសង្ខេបរឿង។",
        "voices": {
            "male_normal": ("km-KH-PisethNeural", "+0Hz", "+0%"),
            "male_deep": ("km-KH-PisethNeural", "-14Hz", "-4%"),
            "male_young": ("km-KH-PisethNeural", "+12Hz", "+6%"),
            "female_normal": ("km-KH-SreymomNeural", "+0Hz", "+0%"),
            "female_young": ("km-KH-SreymomNeural", "+12Hz", "+5%"),
            "female_mature": ("km-KH-SreymomNeural", "-10Hz", "-5%"),
            "child_high": ("km-KH-SreymomNeural", "+24Hz", "+8%"),
        },
    },
    "th": {
        "name": "Thai (ไทย)",
        "sample": "สวัสดีครับ ยินดีต้อนรับสู่สรุปหนังครับ",
        "voices": {
            "male_normal": ("th-TH-NiwatNeural", "+0Hz", "+0%"),
            "male_deep": ("th-TH-NiwatNeural", "-14Hz", "-4%"),
            "male_young": ("th-TH-NiwatNeural", "+12Hz", "+6%"),
            "female_normal": ("th-TH-PremwadeeNeural", "+0Hz", "+0%"),
            "female_young": ("th-TH-PremwadeeNeural", "+12Hz", "+5%"),
            "female_mature": ("th-TH-PremwadeeNeural", "-10Hz", "-5%"),
            "child_high": ("th-TH-PremwadeeNeural", "+24Hz", "+8%"),
        },
    },
    "ko": {
        "name": "Korean",
        "sample": "안녕하세요, 영화 요약에 오신 것을 환영합니다.",
        "voices": {
            "male_normal": ("ko-KR-InJoonNeural", "+0Hz", "+0%"),
            "male_deep": ("ko-KR-HyunsuMultilingualNeural", "-10Hz", "-3%"),
            "male_young": ("ko-KR-InJoonNeural", "+12Hz", "+5%"),
            "female_normal": ("ko-KR-SunHiNeural", "+0Hz", "+0%"),
            "female_young": ("ko-KR-SunHiNeural", "+12Hz", "+5%"),
            "female_mature": ("ko-KR-SunHiNeural", "-10Hz", "-5%"),
            "child_high": ("ko-KR-SunHiNeural", "+24Hz", "+8%"),
        },
    },
    "hi": {
        "name": "Hindi",
        "sample": "नमस्ते, मूवी रीकैप में आपका स्वागत है।",
        "voices": {
            "male_normal": ("hi-IN-MadhurNeural", "+0Hz", "+0%"),
            "male_deep": ("hi-IN-MadhurNeural", "-14Hz", "-4%"),
            "male_young": ("hi-IN-MadhurNeural", "+12Hz", "+6%"),
            "female_normal": ("hi-IN-SwaraNeural", "+0Hz", "+0%"),
            "female_young": ("hi-IN-SwaraNeural", "+12Hz", "+5%"),
            "female_mature": ("hi-IN-SwaraNeural", "-10Hz", "-5%"),
            "child_high": ("hi-IN-SwaraNeural", "+24Hz", "+8%"),
        },
    },
}

NEWS_TOPICS = {
    "all": "world breaking news",
    "world": "world politics international news",
    "football": "football Premier League Champions League highlights",
    "movies": "movie trailer box office entertainment news",
    "tech-ai": "AI technology gadget news",
    "combat-sports": "UFC MMA boxing highlights",
}


def set_job(job_id: str, percent: int, step: str, status: str = "running", result=None, error: str = ""):
    if len(JOBS) > 40:
        for k in list(JOBS.keys())[:10]:
            JOBS.pop(k, None)
    JOBS[job_id] = {"job_id": job_id, "status": status, "percent": percent, "step": step, "result": result, "error": error}


def resolve_tts(target_lang: str, profile: str):
    cfg = LANG_VOICES.get(target_lang, LANG_VOICES["my"])
    return cfg["voices"].get(profile, cfg["voices"]["male_normal"])


def get_media_duration(filepath: str, fallback: float = 4.0) -> float:
    if shutil.which("ffprobe"):
        try:
            out = subprocess.check_output(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", filepath],
                stderr=subprocess.DEVNULL,
            ).decode().strip()
            val = float(out)
            if val > 0.4:
                return val
        except Exception:
            pass
    return fallback


def save_b64_png(b64_str: str, out_path: str) -> bool:
    if not b64_str or "," not in b64_str:
        return False
    try:
        raw = base64.b64decode(b64_str.split(",", 1)[1])
        with open(out_path, "wb") as f:
            f.write(raw)
        return os.path.exists(out_path) and os.path.getsize(out_path) > 50
    except Exception:
        return False


def call_gemini_fallback(client, contents, preferred_model: str = "gemini-3.8-flash", schema=None):
    models_to_try = []
    for m in [preferred_model, "gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-4-hydrogen"]:
        if m and m not in models_to_try:
            models_to_try.append(m)
    cfg = types.GenerateContentConfig(response_mime_type="application/json", response_schema=schema) if schema else types.GenerateContentConfig(response_mime_type="application/json")
    last_err = None
    for m in models_to_try:
        try:
            res = client.models.generate_content(model=m, contents=contents, config=cfg)
            return res.text, m
        except Exception as e:
            last_err = e
            continue
    raise last_err


async def call_openai_compat(base_url: str, api_key: str, model: str, system_msg: str, user_msg: str) -> str:
    async with httpx.AsyncClient(timeout=60) as hc:
        res = await hc.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "messages": [{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}],
            },
        )
        if res.status_code != 200:
            raise RuntimeError(f"API {res.status_code}: {res.text[:200]}")
        txt = res.json()["choices"][0]["message"]["content"]
        # Strip optional markdown code fences
        txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt.strip(), flags=re.MULTILINE)
        return txt


async def run_text_ai_chain(prompt: str, system_msg: str, keys: dict, schema=None):
    g_key = (keys.get("gemini") or os.environ.get("GEMINI_API_KEY", "")).strip()
    q_key = (keys.get("groq") or os.environ.get("GROQ_API_KEY", "")).strip()
    or_key = (keys.get("openrouter") or os.environ.get("OPENROUTER_API_KEY", "")).strip()
    sn_key = (keys.get("sambanova") or os.environ.get("SAMBANOVA_API_KEY", "")).strip()

    errors = []
    if g_key:
        try:
            txt, used = await asyncio.to_thread(call_gemini_fallback, genai.Client(api_key=g_key), prompt, "gemini-3.8-flash", schema)
            return json.loads(txt), used
        except Exception as e:
            errors.append(f"Gemini: {e}")

    if q_key:
        try:
            txt = await call_openai_compat("https://api.groq.com/openai/v1", q_key, "openai/gpt-oss-120b", system_msg, prompt)
            return json.loads(txt), "Groq"
        except Exception as e:
            errors.append(f"Groq: {e}")

    if or_key:
        try:
            txt = await call_openai_compat("https://openrouter.ai/api/v1", or_key, "openrouter/free", system_msg, prompt)
            return json.loads(txt), "OpenRouter"
        except Exception as e:
            errors.append(f"OpenRouter: {e}")

    if sn_key:
        try:
            txt = await call_openai_compat("https://api.sambanova.ai/v1", sn_key, "gpt-oss-120b", system_msg, prompt)
            return json.loads(txt), "SambaNova"
        except Exception as e:
            errors.append(f"SambaNova: {e}")

    raise RuntimeError(" | ".join(errors) or "API Key ထည့်ပေးပါ")


class LinkRequest(BaseModel):
    url: str
    cookies_text: str = ""


class TranslateScriptRequest(BaseModel):
    scenes: list[dict]
    target_lang: str = "my"
    keys: dict = {}


class TranslateNewsRequest(BaseModel):
    titles: list[str]
    target_lang: str = "my"
    keys: dict = {}


class TtsLineRequest(BaseModel):
    target_lang: str = "my"
    profile: str = "male_normal"
    text: str = ""


class ScenePayload(BaseModel):
    speaker: str = "Speaker 1"
    text: str
    videoStartSec: float = 0
    durationSec: float = 4
    sub_png: str = ""


class RenderAudioRequest(BaseModel):
    target_lang: str = "my"
    scenes: list[ScenePayload]
    speaker_voices: dict[str, str]
    recap_mode: str = "character"
    single_voice: str = "male_normal"


class ExportVideoRequest(BaseModel):
    target_lang: str = "my"
    scenes: list[ScenePayload]
    speaker_voices: dict[str, str]
    recap_mode: str = "character"
    single_voice: str = "male_normal"
    server_video_path: str = ""
    ratio: str = "16:9"
    flip: bool = False
    zoom: bool = False
    color_grade: bool = True
    orig_vol: float = 0.0
    # Blur Box (0..100 percent)
    blur_on: bool = False
    blur_px: int = 8
    blur_x: float = 10
    blur_y: float = 78
    blur_w: float = 80
    blur_h: float = 16
    # Subtitle toggle (PNG rendered in browser for exact X/Y/Size/Font)
    sub_on: bool = True
    # Logo PNG & transform (0..100 percent)
    logo_png: str = ""
    logo_x: float = 82
    logo_y: float = 5
    logo_w: float = 14
    logo_opacity: float = 0.9
    # Watermark PNG & transform
    wm_png: str = ""
    wm_x: float = 5
    wm_y: float = 8
    wm_w: float = 22
    wm_opacity: float = 0.7
    wm_moving: bool = False


class SplitVideoRequest(BaseModel):
    video_url: str
    minutes_per_part: float = 5.0


class ViralKitRequest(BaseModel):
    scenes: list[ScenePayload]
    target_lang: str = "my"
    keys: dict = {}


class DetectedSpeaker(BaseModel):
    speaker_id: str
    role_desc: str
    auto_profile: str


class AnalyzedScene(BaseModel):
    speaker: str
    videoStartSec: int
    durationSec: int
    original_line: str
    text: str


class VideoAnalysisOutput(BaseModel):
    speakers: list[DetectedSpeaker]
    scenes: list[AnalyzedScene]


@app.get("/")
def home():
    return FileResponse("index.html")


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "gemini": bool(os.environ.get("GEMINI_API_KEY")),
        "groq": bool(os.environ.get("GROQ_API_KEY")),
        "openrouter": bool(os.environ.get("OPENROUTER_API_KEY")),
        "sambanova": bool(os.environ.get("SAMBANOVA_API_KEY")),
    }


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job expired or server restarted")
    return job


async def _pre_extract_audio(video_path: str):
    if shutil.which("ffmpeg") and os.path.exists(video_path):
        fast_mp3 = f"{video_path}.fast.mp3"
        tmp_mp3 = f"{video_path}.tmp.mp3"
        await asyncio.to_thread(
            subprocess.run,
            ["ffmpeg", "-y", "-i", video_path, "-vn", "-ac", "1", "-ar", "16000", "-b:a", "12k", tmp_mp3],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        if os.path.exists(tmp_mp3) and os.path.getsize(tmp_mp3) > 500:
            os.replace(tmp_mp3, fast_mp3)


@app.post("/api/upload-source")
async def upload_source_video(file: UploadFile = File(...)):
    uid = uuid.uuid4().hex[:8]
    ext = os.path.splitext(file.filename or "")[1] or ".mp4"
    dl_name = f"src_{uid}{ext}"
    dest = os.path.join(DOWNLOAD_DIR, dl_name)
    with open(dest, "wb") as out:
        shutil.copyfileobj(file.file, out)
    asyncio.create_task(_pre_extract_audio(dest))
    return {"server_video_url": f"/downloads/{dl_name}"}


@app.get("/api/video-news")
async def get_video_news(date: str = Query(default=datetime.utcnow().strftime("%Y-%m-%d")), category: str = Query(default="all")):
    q = NEWS_TOPICS.get(category, NEWS_TOPICS["all"])
    videos = []
    try:
        params = {"fields": "id,title,thumbnail_360_url,duration,url,created_time,owner.screenname", "search": q, "sort": "recent", "limit": 10}
        try:
            dt = datetime.strptime(date, "%Y-%m-%d")
            if dt.date() < datetime.utcnow().date():
                params["created_after"] = int(dt.timestamp())
                params["created_before"] = int((dt + timedelta(days=1)).timestamp())
        except ValueError:
            pass
        async with httpx.AsyncClient(timeout=10) as hc:
            res = await hc.get("https://api.dailymotion.com/videos", params=params)
            if res.status_code == 200:
                lst = res.json().get("list", [])
                if not lst and "created_after" in params:
                    params.pop("created_after", None)
                    params.pop("created_before", None)
                    res2 = await hc.get("https://api.dailymotion.com/videos", params=params)
                    if res2.status_code == 200:
                        lst = res2.json().get("list", [])
                for v in lst:
                    if v.get("url"):
                        videos.append({"id": v["id"], "title": v.get("title", "News"), "thumbnail": v.get("thumbnail_360_url") or "", "duration": int(v.get("duration") or 0), "source": v.get("owner.screenname") or "Dailymotion", "video_url": v["url"], "platform": "Dailymotion"})
    except Exception:
        pass

    if len(videos) < 6:
        def yt_search():
            out = []
            try:
                with yt_dlp.YoutubeDL({"quiet": True, "extract_flat": True, "skip_download": True}) as ydl:
                    info = ydl.extract_info(f"ytsearch6:{q} {date}", download=False)
                    for e in (info or {}).get("entries", []):
                        vid = e.get("id")
                        if vid:
                            out.append({"id": vid, "title": e.get("title", "News"), "thumbnail": f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg", "duration": int(e.get("duration") or 0), "source": e.get("uploader") or "YouTube", "video_url": f"https://www.youtube.com/watch?v={vid}", "platform": "YouTube"})
            except Exception:
                pass
            return out
        videos.extend(await asyncio.to_thread(yt_search))
    return {"date": date, "category": category, "videos": videos[:12]}


@app.post("/api/translate-news")
async def translate_news(req: TranslateNewsRequest):
    out_lang = LANG_VOICES.get(req.target_lang, LANG_VOICES["my"])["name"]
    numbered = NL.join([f"{i+1}. {t}" for i, t in enumerate(req.titles[:12])])
    prompt = f"Translate these {len(req.titles[:12])} video news titles into natural {out_lang}. Return strict JSON {{\"translations\": [...]}}:" + NL + numbered
    data, _ = await run_text_ai_chain(prompt, "Return valid JSON only.", req.keys)
    return data


@app.post("/api/translate-script")
async def translate_script_lines(req: TranslateScriptRequest):
    out_lang = LANG_VOICES.get(req.target_lang, LANG_VOICES["my"])["name"]
    lines = [sc.get("text", "") for sc in req.scenes]
    numbered = NL.join([f"{i+1}. {t}" for i, t in enumerate(lines)])
    prompt = f"Translate all {len(lines)} dialogue/recap lines into natural spoken {out_lang}. Keep exact count ({len(lines)}). Return strict JSON {{\"translations\": [...]}}:" + NL + numbered
    data, used = await run_text_ai_chain(prompt, "Return valid JSON with key 'translations' list of strings.", req.keys)
    return {"translations": data.get("translations", []), "provider": used}


async def _bg_download_link(job_id: str, url: str, cookies_text: str):
    cookie_path = ""
    try:
        set_job(job_id, 20, "Link မှ Video Download ဆွဲနေပါသည်...")
        if cookies_text.strip():
            cookie_path = os.path.join(UPLOAD_DIR, f"{job_id}_cookies.txt")
            with open(cookie_path, "w", encoding="utf-8") as cf:
                cf.write(cookies_text.strip())

        def do_dl():
            has_ffmpeg = shutil.which("ffmpeg") is not None
            opts = {
                "outtmpl": os.path.join(DOWNLOAD_DIR, f"{job_id}.%(ext)s"),
                "format": "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/b" if has_ffmpeg else "b[ext=mp4]/b",
                "noplaylist": True, "http_headers": {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}, "quiet": True,
            }
            if has_ffmpeg:
                opts["merge_output_format"] = "mp4"
            if cookie_path:
                opts["cookiefile"] = cookie_path
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=True)
                return {"title": info.get("title", "Video"), "extractor": info.get("extractor_key", "Video")}

        meta = await asyncio.to_thread(do_dl)
        video_file = next((os.path.basename(os.path.join(DOWNLOAD_DIR, f"{job_id}.{ext}")) for ext in ["mp4", "webm", "mkv", "mov"] if os.path.exists(os.path.join(DOWNLOAD_DIR, f"{job_id}.{ext}"))), None)
        if not video_file:
            raise RuntimeError("Video ဖိုင် ရှာမတွေ့ပါ")

        full_vpath = os.path.join(DOWNLOAD_DIR, video_file)
        asyncio.create_task(_pre_extract_audio(full_vpath))
        set_job(job_id, 100, "Download ပြီးစီးပါပြီ!", "done", {"title": meta["title"], "platform": meta["extractor"], "video_url": f"/downloads/{video_file}"})
    except Exception as e:
        set_job(job_id, 0, "Download မအောင်မြင်ပါ", "error", error=str(e))
    finally:
        if cookie_path and os.path.exists(cookie_path):
            os.remove(cookie_path)


@app.post("/api/jobs/download-link")
async def start_download_link_job(req: LinkRequest):
    if not req.url.strip():
        raise HTTPException(status_code=400, detail="URL ထည့်ပါ")
    job_id = f"dl_{uuid.uuid4().hex[:8]}"
    set_job(job_id, 10, "Download Job စတင်နေပါသည်...")
    asyncio.create_task(_bg_download_link(job_id, req.url.strip(), req.cookies_text))
    return {"job_id": job_id}


async def groq_transcribe(audio_path: str, groq_key: str) -> str:
    async with httpx.AsyncClient(timeout=60) as hc:
        with open(audio_path, "rb") as f:
            res = await hc.post(
                "https://api.groq.com/openai/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {groq_key}"},
                files={"file": (os.path.basename(audio_path), f, "audio/mpeg")},
                data={"model": "whisper-large-v3-turbo", "response_format": "verbose_json"},
            )
        if res.status_code != 200:
            return ""
        segs = res.json().get("segments", [])
        return NL.join([f"[{int(s['start'])}s-{int(s['end'])}s] {s['text'].strip()}" for s in segs])


async def _bg_analyze_video(job_id: str, keys: dict, recap_mode: str, source_lang: str, target_lang: str, local_video: str | None, server_video_path: str):
    out_lang_name = LANG_VOICES.get(target_lang, LANG_VOICES["my"])["name"]
    created_full_audio = None
    chunk_files = []
    g_key = (keys.get("gemini") or os.environ.get("GEMINI_API_KEY", "")).strip()
    q_key = (keys.get("groq") or os.environ.get("GROQ_API_KEY", "")).strip()

    try:
        full_audio = None
        if local_video and os.path.exists(local_video):
            pre_mp3 = f"{local_video}.fast.mp3"
            if os.path.exists(pre_mp3) and os.path.getsize(pre_mp3) > 500:
                full_audio = pre_mp3
                set_job(job_id, 20, "အသင့်ခွဲထားသော အသံဖိုင်ကို ဖတ်နေပါသည်...")
            elif shutil.which("ffmpeg"):
                set_job(job_id, 15, "Video ထဲမှ အသံကို ခွဲထုတ်နေပါသည်...")
                created_full_audio = os.path.join(UPLOAD_DIR, f"{job_id}_full.mp3")
                await asyncio.to_thread(
                    subprocess.run,
                    ["ffmpeg", "-y", "-i", local_video, "-vn", "-ac", "1", "-ar", "16000", "-b:a", "12k", created_full_audio],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                if os.path.exists(created_full_audio) and os.path.getsize(created_full_audio) > 500:
                    full_audio = created_full_audio

        if full_audio and shutil.which("ffmpeg"):
            dur_sec = get_media_duration(full_audio, 180.0)
            if dur_sec <= 360:
                chunk_files = [full_audio]
            else:
                set_job(job_id, 25, "Video ရှည်လျား၍ ၅ မိနစ်စီ အပိုင်းများခွဲနေပါသည်...")
                chunk_pattern = os.path.join(UPLOAD_DIR, f"{job_id}_chunk_%03d.mp3")
                await asyncio.to_thread(
                    subprocess.run,
                    ["ffmpeg", "-y", "-i", full_audio, "-f", "segment", "-segment_time", "300", "-reset_timestamps", "1", "-c", "copy", chunk_pattern],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                chunk_files = sorted(glob.glob(os.path.join(UPLOAD_DIR, f"{job_id}_chunk_*.mp3"))) or [full_audio]

        if not chunk_files:
            raise RuntimeError("Video အသံဖိုင် ရှာမတွေ့ပါ")

        mode_instruction = {
            "story": f"Create a complete Story Recap narrated by 'Narrator' telling ALL events in engaging {out_lang_name}.",
            "dubbing": f"Listen carefully and translate ALL dialogues into natural spoken {out_lang_name} labelled as Speaker 1, Speaker 2, Speaker 3.",
            "character": f"Listen carefully to ALL dialogues, identify Speaker 1, Speaker 2, Speaker 3 with gender/age auto_profile, and translate every key dialogue into natural spoken {out_lang_name}.",
        }.get(recap_mode, f"Identify speakers and translate into {out_lang_name}.")

        total_chunks = len(chunk_files)
        done_chunks = 0
        sem = asyncio.Semaphore(3)
        ai_provider = "AI"
        sys_msg = "Return valid JSON with keys 'speakers' (list of speaker_id, role_desc, auto_profile) and 'scenes' (list of speaker, videoStartSec, durationSec, original_line, text). auto_profile must be one of: male_normal, male_deep, male_young, female_normal, female_young, female_mature, child_high."

        async def process_chunk(idx: int, cpath: str):
            nonlocal done_chunks, ai_provider
            async with sem:
                offset = idx * 300
                whisper_text = ""
                if q_key and os.path.getsize(cpath) < 24 * 1024 * 1024:
                    whisper_text = await groq_transcribe(cpath, q_key)

                prompt = (
                    f"Audio Part {idx+1}/{total_chunks} (relative 0s-300s). Original: {source_lang}. Output strictly in {out_lang_name}.{NL}"
                    f"Task: {mode_instruction}{NL}"
                    f"Cover ALL moments chronologically with videoStartSec, durationSec (3-8), speaker, original_line, and text.{NL}"
                    + (f"Transcript:{NL}{whisper_text[:15000]}{NL}" if whisper_text else "")
                )

                part_dict = None
                if whisper_text:
                    part_dict, ai_provider = await run_text_ai_chain(prompt, sys_msg, keys, VideoAnalysisOutput)
                elif g_key:
                    with open(cpath, "rb") as af:
                        audio_bytes = af.read()
                    contents = [types.Part.from_bytes(data=audio_bytes, mime_type="audio/mpeg"), prompt]
                    raw_txt, ai_provider = await asyncio.to_thread(call_gemini_fallback, genai.Client(api_key=g_key), contents, "gemini-3.8-flash", VideoAnalysisOutput)
                    part_dict = VideoAnalysisOutput.model_validate_json(raw_txt).model_dump()
                else:
                    raise RuntimeError("Audio နားထောင်ရန် Gemini Key သို့မဟုတ် Groq Key ထည့်ပေးပါ")

                for sc in part_dict.get("scenes", []):
                    sc["videoStartSec"] = int(sc.get("videoStartSec", 0)) + offset

                done_chunks += 1
                set_job(job_id, 30 + int((done_chunks / total_chunks) * 65), f"အပိုင်း ({done_chunks}/{total_chunks}) Script ထုတ်ပြီးပါပြီ...")
                return part_dict

        set_job(job_id, 30, f"AI က အပိုင်း {total_chunks} ခုကို နားထောင်နေပါသည်...")
        chunk_results = await asyncio.gather(*[process_chunk(i, cp) for i, cp in enumerate(chunk_files)])

        speakers_map: dict[str, dict] = {}
        all_scenes: list[dict] = []
        for pd in chunk_results:
            for sp in pd.get("speakers", []):
                sid = sp.get("speaker_id", "Speaker 1")
                if sid not in speakers_map:
                    speakers_map[sid] = sp
            all_scenes.extend(pd.get("scenes", []))

        all_scenes.sort(key=lambda x: x.get("videoStartSec", 0))
        final_speakers = list(speakers_map.values()) or [{"speaker_id": "Speaker 1", "role_desc": "Speaker", "auto_profile": "male_normal"}]
        set_job(job_id, 100, "100% ပြီးစီးပါပြီ! Script အားလုံး ထွက်ပေါ်လာပါပြီ", "done", {
            "speakers": final_speakers, "scenes": all_scenes, "server_video_url": server_video_path, "ai_provider": ai_provider
        })
    except Exception as e:
        set_job(job_id, 0, "Script ထုတ်ရာတွင် Error ဖြစ်ပါသည်", "error", error=str(e))
    finally:
        for p in chunk_files + ([created_full_audio] if created_full_audio else []):
            if p and p.startswith(UPLOAD_DIR) and os.path.exists(p):
                os.remove(p)


@app.post("/api/jobs/analyze")
async def start_analyze_job(
    keys_json: str = Form("{}"),
    recap_mode: str = Form("character"),
    source_lang: str = Form("Auto Detect"),
    target_lang: str = Form("my"),
    server_video_path: str = Form(""),
    file: UploadFile | None = File(None),
):
    try:
        keys = json.loads(keys_json)
    except Exception:
        keys = {}

    job_id = f"ai_{uuid.uuid4().hex[:8]}"
    local_video = None
    saved_server_url = server_video_path

    if file and file.filename:
        ext = os.path.splitext(file.filename)[1] or ".mp4"
        dl_name = f"src_{job_id}{ext}"
        local_video = os.path.join(DOWNLOAD_DIR, dl_name)
        with open(local_video, "wb") as out:
            shutil.copyfileobj(file.file, out)
        saved_server_url = f"/downloads/{dl_name}"
    elif server_video_path:
        candidate = os.path.join(DOWNLOAD_DIR, os.path.basename(server_video_path))
        if os.path.exists(candidate):
            local_video = candidate

    set_job(job_id, 10, "Background AI Job စတင်နေပါသည်...")
    asyncio.create_task(_bg_analyze_video(job_id, keys, recap_mode, source_lang, target_lang, local_video, saved_server_url))
    return {"job_id": job_id}


@app.post("/api/tts-line")
async def tts_single_line(req: TtsLineRequest):
    voice, pitch, rate = resolve_tts(req.target_lang, req.profile)
    spoken = req.text.strip() or LANG_VOICES.get(req.target_lang, LANG_VOICES["my"])["sample"]
    fname = f"line_{uuid.uuid4().hex[:8]}.mp3"
    fpath = os.path.join(DOWNLOAD_DIR, fname)
    await edge_tts.Communicate(spoken, voice=voice, rate=rate, pitch=pitch).save(fpath)
    return {"audio_url": f"/downloads/{fname}", "duration": round(get_media_duration(fpath, 4.0), 1)}


async def _bg_render_dubbing(job_id: str, req: RenderAudioRequest):
    try:
        total = max(1, len(req.scenes))
        done_count = 0
        set_job(job_id, 10, f"စာကြောင်း {total} ခုလုံးကို အသံပြောင်းနေပါသည်...")

        async def synth_one(idx: int, sc: ScenePayload):
            nonlocal done_count
            prof_key = req.single_voice if req.recap_mode in ("story", "dubbing") else req.speaker_voices.get(sc.speaker, "male_normal")
            voice, pitch, rate = resolve_tts(req.target_lang, prof_key)
            seg_name = f"{job_id}_seg_{idx}.mp3"
            seg_path = os.path.join(DOWNLOAD_DIR, seg_name)
            await edge_tts.Communicate(sc.text.strip() or " ", voice=voice, rate=rate, pitch=pitch).save(seg_path)
            done_count += 1
            set_job(job_id, 10 + int((done_count / total) * 75), f"အသံ {done_count}/{total} ပြီးစီးပါပြီ...")
            return seg_path, f"/downloads/{seg_name}", round(get_media_duration(seg_path, sc.durationSec), 1)

        results = await asyncio.gather(*[synth_one(i, sc) for i, sc in enumerate(req.scenes)])
        seg_files = [r[0] for r in results]
        scene_urls = [r[1] for r in results]
        durations = [r[2] for r in results]

        set_job(job_id, 90, "စုစုပေါင်း Voiceover ဖိုင် ပေါင်းစပ်နေပါသည်...")
        out_mp3_name = f"{job_id}_dubbed.mp3"
        out_mp3_path = os.path.join(DOWNLOAD_DIR, out_mp3_name)

        if shutil.which("ffmpeg"):
            concat_txt = os.path.join(UPLOAD_DIR, f"{job_id}_aud.txt")
            with open(concat_txt, "w") as f:
                for sf in seg_files:
                    f.write(f"file '{os.path.abspath(sf)}'{NL}")
            await asyncio.to_thread(subprocess.run, ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_txt, "-c", "copy", out_mp3_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            os.remove(concat_txt)
        else:
            with open(out_mp3_path, "wb") as out_f:
                for sf in seg_files:
                    with open(sf, "rb") as in_f:
                        out_f.write(in_f.read())

        set_job(job_id, 100, "အသံအားလုံး ပြောင်းလဲပြီးပါပြီ!", "done", {"audio_url": f"/downloads/{out_mp3_name}", "scene_audio_urls": scene_urls, "scene_durations": durations})
    except Exception as e:
        set_job(job_id, 0, "Voiceover Error", "error", error=str(e))


@app.post("/api/jobs/render-voice")
async def start_render_voice_job(req: RenderAudioRequest):
    job_id = f"tts_{uuid.uuid4().hex[:8]}"
    set_job(job_id, 5, "Voiceover Job စတင်နေပါသည်...")
    asyncio.create_task(_bg_render_dubbing(job_id, req))
    return {"job_id": job_id}


# Step 4: Full Visual Editor Pre-Render Export (Blur Box + Logo + Moving Watermark + PNG Subtitles + Audio)
async def _bg_export_video(job_id: str, req: ExportVideoRequest):
    temp_files = []
    try:
        if not shutil.which("ffmpeg"):
            raise RuntimeError("Server တွင် FFmpeg မရှိပါ")
        src_video = os.path.join(DOWNLOAD_DIR, os.path.basename(req.server_video_path)) if req.server_video_path else ""
        if not src_video or not os.path.exists(src_video):
            raise RuntimeError("Step 1 မှ Video ဖိုင် အရင်တင်ပေးပါ")

        total = max(1, len(req.scenes))
        set_job(job_id, 12, "Voiceover အသံဖိုင်များ ပြင်ဆင်နေပါသည်...")

        async def make_aud(idx: int, sc: ScenePayload):
            prof_key = req.single_voice if req.recap_mode in ("story", "dubbing") else req.speaker_voices.get(sc.speaker, "male_normal")
            voice, pitch, rate = resolve_tts(req.target_lang, prof_key)
            p = os.path.join(UPLOAD_DIR, f"{job_id}_a_{idx}.mp3")
            await edge_tts.Communicate(sc.text.strip() or " ", voice=voice, rate=rate, pitch=pitch).save(p)
            return p, max(2.0, get_media_duration(p, sc.durationSec))

        aud_results = await asyncio.gather(*[make_aud(i, sc) for i, sc in enumerate(req.scenes)])
        aud_files = [r[0] for r in aud_results]
        sync_durations = [r[1] for r in aud_results]
        temp_files.extend(aud_files)

        W, H = (720, 1280) if req.ratio == "9:16" else (1080, 1080) if req.ratio == "1:1" else (1280, 720)
        base_filters = [f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}"]
        if req.zoom:
            base_filters.append("scale=iw*1.08:ih*1.08,crop=iw/1.08:ih/1.08")
        if req.flip:
            base_filters.append("hflip")
        if req.color_grade:
            base_filters.append("eq=contrast=1.08:saturation=1.15")
        base_str = ",".join(base_filters)

        # Compute Blur Box pixel coordinates
        bx = max(0, min(W - 10, int((req.blur_x / 100.0) * W)))
        by = max(0, min(H - 10, int((req.blur_y / 100.0) * H)))
        bw = max(16, min(W - bx, int((req.blur_w / 100.0) * W)))
        bh = max(16, min(H - by, int((req.blur_h / 100.0) * H)))
        blur_rad = max(1, min(20, int(req.blur_px), min(bw, bh) // 4))

        clip_files = []
        for idx, sc in enumerate(req.scenes):
            set_job(job_id, 25 + int((idx / total) * 45), f"အခန်း ({idx+1}/{total}) Blur/Subtitle/Video ပြုပြင်နေပါသည်...")
            cpath = os.path.join(UPLOAD_DIR, f"{job_id}_v_{idx}.mp4")
            dur = sync_durations[idx]
            sub_path = os.path.join(UPLOAD_DIR, f"{job_id}_sub_{idx}.png")
            has_sub = req.sub_on and save_b64_png(sc.sub_png, sub_path)
            if has_sub:
                temp_files.append(sub_path)

            cmd = ["ffmpeg", "-y", "-ss", str(max(0, int(sc.videoStartSec))), "-i", src_video, "-t", f"{dur:.2f}"]
            fc_parts = [f"[0:v]{base_str}[v0]"]
            cur_v = "v0"

            if req.blur_on:
                fc_parts.append(f"[{cur_v}]split=2[bg{idx}][bsrc{idx}]")
                fc_parts.append(f"[bsrc{idx}]crop={bw}:{bh}:{bx}:{by},boxblur={blur_rad}:1[bl{idx}]")
                fc_parts.append(f"[bg{idx}][bl{idx}]overlay={bx}:{by}[vb{idx}]")
                cur_v = f"vb{idx}"

            if has_sub:
                cmd.extend(["-i", sub_path])
                fc_parts.append(f"[1:v]scale={W}:{H}[spng{idx}]")
                fc_parts.append(f"[{cur_v}][spng{idx}]overlay=0:0[vs{idx}]")
                cur_v = f"vs{idx}"

            fc_parts.append(f"[{cur_v}]fps=24[vout]")
            cmd.extend(["-filter_complex", ";".join(fc_parts), "-map", "[vout]"])

            if req.orig_vol > 0.01:
                cmd.extend(["-map", "0:a?", "-af", f"volume={req.orig_vol:.2f}"])
            else:
                cmd.append("-an")

            cmd.extend(["-c:v", "libx264", "-preset", "ultrafast", cpath])
            await asyncio.to_thread(subprocess.run, cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if os.path.exists(cpath):
                clip_files.append(cpath)
                temp_files.append(cpath)

        if not clip_files:
            raise RuntimeError("Video ဖြတ်တောက်၍မရပါ")

        set_job(job_id, 75, "Logo, Watermark နှင့် Voiceover ကို ပေါင်းစပ်နေပါသည်...")
        v_txt = os.path.join(UPLOAD_DIR, f"{job_id}_vlist.txt")
        a_txt = os.path.join(UPLOAD_DIR, f"{job_id}_alist.txt")
        merged_aud = os.path.join(UPLOAD_DIR, f"{job_id}_merged.mp3")
        body_mp4 = os.path.join(UPLOAD_DIR, f"{job_id}_body.mp4")
        out_mp4_name = f"{job_id}_recap_final.mp4"
        out_mp4_path = os.path.join(DOWNLOAD_DIR, out_mp4_name)
        temp_files.extend([v_txt, a_txt, merged_aud, body_mp4])

        with open(v_txt, "w") as f:
            for cf in clip_files:
                f.write(f"file '{os.path.abspath(cf)}'{NL}")
        with open(a_txt, "w") as f:
            for af in aud_files:
                f.write(f"file '{os.path.abspath(af)}'{NL}")

        await asyncio.to_thread(subprocess.run, ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", a_txt, "-c", "copy", merged_aud], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        await asyncio.to_thread(subprocess.run, ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", v_txt, "-c", "copy", body_mp4], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        logo_path = os.path.join(UPLOAD_DIR, f"{job_id}_logo.png")
        wm_path = os.path.join(UPLOAD_DIR, f"{job_id}_wm.png")
        has_logo = save_b64_png(req.logo_png, logo_path)
        has_wm = save_b64_png(req.wm_png, wm_path)
        if has_logo:
            temp_files.append(logo_path)
        if has_wm:
            temp_files.append(wm_path)

        # Final Pass: Overlay Logo + Static/Moving Watermark + Mix Audio
        final_cmd = ["ffmpeg", "-y", "-i", body_mp4, "-i", merged_aud]
        in_idx = 2
        fc = []
        v_node = "0:v"

        if has_logo:
            final_cmd.extend(["-i", logo_path])
            lw = max(24, int((req.logo_w / 100.0) * W))
            lx = int((req.logo_x / 100.0) * W)
            ly = int((req.logo_y / 100.0) * H)
            fc.append(f"[{in_idx}:v]scale={lw}:-1,format=rgba,colorchannelmixer=aa={req.logo_opacity:.2f}[lg]")
            fc.append(f"[{v_node}][lg]overlay=x={lx}:y={ly}[vl]")
            v_node = "vl"
            in_idx += 1

        if has_wm:
            final_cmd.extend(["-i", wm_path])
            ww = max(32, int((req.wm_w / 100.0) * W))
            fc.append(f"[{in_idx}:v]scale={ww}:-1,format=rgba,colorchannelmixer=aa={req.wm_opacity:.2f}[wm]")
            if req.wm_moving:
                fc.append(f"[{v_node}][wm]overlay=x='(W-w)/2+(W-w)*0.36*sin(t*0.7)':y='(H-h)/2+(H-h)*0.30*cos(t*0.5)'[vw]")
            else:
                wx = int((req.wm_x / 100.0) * W)
                wy = int((req.wm_y / 100.0) * H)
                fc.append(f"[{v_node}][wm]overlay=x={wx}:y={wy}[vw]")
            v_node = "vw"

        if fc:
            final_cmd.extend(["-filter_complex", ";".join(fc), "-map", f"[{v_node}]", "-map", "1:a", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", out_mp4_path])
        else:
            final_cmd.extend(["-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-shortest", out_mp4_path])

        await asyncio.to_thread(subprocess.run, final_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if not os.path.exists(out_mp4_path):
            raise RuntimeError("Final MP4 Export မအောင်မြင်ပါ")

        total_dur = round(get_media_duration(out_mp4_path, sum(sync_durations)), 1)
        set_job(job_id, 100, "Pre-Render ပြီးစီးပါပြီ! စစ်ဆေးပြီး Save (သို့) အပိုင်းခွဲနိုင်ပါပြီ", "done", {
            "video_url": f"/downloads/{out_mp4_name}",
            "total_duration": total_dur,
        })
    except Exception as e:
        set_job(job_id, 0, "Export Error", "error", error=str(e))
    finally:
        for p in temp_files:
            if p and os.path.exists(p):
                os.remove(p)


@app.post("/api/jobs/export-video")
async def start_export_video_job(req: ExportVideoRequest):
    job_id = f"exp_{uuid.uuid4().hex[:8]}"
    set_job(job_id, 5, "Video Editing & Render စတင်နေပါသည်...")
    asyncio.create_task(_bg_export_video(job_id, req))
    return {"job_id": job_id}


# Split Final Video into Equal Minute Parts (Part 1, 2, 3...)
@app.post("/api/jobs/split-video")
async def split_video_parts(req: SplitVideoRequest):
    src = os.path.join(DOWNLOAD_DIR, os.path.basename(req.video_url))
    if not os.path.exists(src):
        raise HTTPException(status_code=404, detail="Pre-Rendered Video ရှာမတွေ့ပါ")
    if not shutil.which("ffmpeg"):
        raise HTTPException(status_code=500, detail="FFmpeg မရှိပါ")

    seg_sec = max(10, int(req.minutes_per_part * 60))
    split_id = f"part_{uuid.uuid4().hex[:6]}"
    pattern = os.path.join(DOWNLOAD_DIR, f"{split_id}_%03d.mp4")

    await asyncio.to_thread(
        subprocess.run,
        ["ffmpeg", "-y", "-i", src, "-f", "segment", "-segment_time", str(seg_sec), "-reset_timestamps", "1", "-c", "copy", pattern],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    files = sorted(glob.glob(os.path.join(DOWNLOAD_DIR, f"{split_id}_*.mp4")))
    parts = []
    for idx, fp in enumerate(files):
        parts.append({
            "part": idx + 1,
            "url": f"/downloads/{os.path.basename(fp)}",
            "duration": round(get_media_duration(fp, 0), 1),
        })
    return {"parts": parts}


@app.post("/api/viral-kit")
async def generate_viral_kit(req: ViralKitRequest):
    out_lang = LANG_VOICES.get(req.target_lang, LANG_VOICES["my"])["name"]
    script_sample = NL.join([s.text for s in req.scenes])[:4000]
    prompt = f"Based on this recap script, generate viral metadata strictly in {out_lang}. Return strict JSON with keys: 'titles' (5 titles), 'hooks' (3 hooks), 'thumbnail_texts' (4 short texts), 'hashtags' (10 hashtags string):" + NL + script_sample
    data, _ = await run_text_ai_chain(prompt, "Return valid JSON only.", req.keys)
    return data


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
