import os
import re
import glob
import json
import uuid
import shutil
import zipfile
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

TARGET_LANGS = {
    "my": {"name": "Myanmar (Burmese Unicode)", "male": "my-MM-ThihaNeural", "female": "my-MM-NilarNeural", "sample": "မင်္ဂလာပါ ရွှေနန္ဒာအိမ့် Studio မှ ကြိုဆိုပါတယ်"},
    "en": {"name": "English", "male": "en-US-GuyNeural", "female": "en-US-JennyNeural", "sample": "Hello, welcome to Shwe Nandar Eaint Studio."},
    "ja": {"name": "Japanese", "male": "ja-JP-KeitaNeural", "female": "ja-JP-NanamiNeural", "sample": "こんにちは、映画の要約へようこそ。"},
    "km": {"name": "Khmer (Cambodian)", "male": "km-KH-PisethNeural", "female": "km-KH-SreymomNeural", "sample": "សួស្តី សូមស្វាគមន៍មកកាន់ការសង្ខេបរឿង។"},
    "th": {"name": "Thai (ไทย)", "male": "th-TH-NiwatNeural", "female": "th-TH-PremwadeeNeural", "sample": "สวัสดีครับ ยินดีต้อนรับสู่สรุปหนังครับ"},
    "ko": {"name": "Korean", "male": "ko-KR-InJoonNeural", "female": "ko-KR-SunHiNeural", "sample": "안녕하세요, 영화 요약에 오신 것을 환영합니다."},
    "hi": {"name": "Hindi", "male": "hi-IN-MadhurNeural", "female": "hi-IN-SwaraNeural", "sample": "नमस्ते, मूवी रीकैप में आपका स्वागत है।"},
}

PROFILE_MODIFIERS = {
    "male_normal": ("male", "+0Hz", "+0%"),
    "male_deep": ("male", "-14Hz", "-4%"),
    "male_young": ("male", "+12Hz", "+6%"),
    "female_normal": ("female", "+0Hz", "+0%"),
    "female_young": ("female", "+12Hz", "+5%"),
    "female_mature": ("female", "-10Hz", "-5%"),
    "child_high": ("female", "+24Hz", "+8%"),
}

NEWS_TOPICS = {
    "all": {"q": "world breaking news", "dm_chan": "news"},
    "world": {"q": "world politics international news", "dm_chan": "news"},
    "football": {"q": "football Premier League Champions League highlights", "dm_chan": "sport"},
    "movies": {"q": "movie trailer box office entertainment news", "dm_chan": "shortfilms"},
    "tech-ai": {"q": "AI technology gadget news", "dm_chan": "tech"},
    "combat-sports": {"q": "UFC MMA boxing highlights", "dm_chan": "sport"},
}


def set_job(job_id: str, percent: int, step: str, status: str = "running", result=None, error: str = ""):
    if len(JOBS) > 40:
        for k in list(JOBS.keys())[:10]:
            JOBS.pop(k, None)
    JOBS[job_id] = {"job_id": job_id, "status": status, "percent": percent, "step": step, "result": result, "error": error}


def resolve_tts(target_lang: str, profile: str):
    cfg = TARGET_LANGS.get(target_lang, TARGET_LANGS["my"])
    gender, pitch, rate = PROFILE_MODIFIERS.get(profile, ("male", "+0Hz", "+0%"))
    return cfg[gender], pitch, rate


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


class LinkRequest(BaseModel):
    url: str
    cookies_text: str = ""


class TranslateNewsRequest(BaseModel):
    titles: list[str]
    target_lang: str = "my"
    gemini_api_key: str = ""
    groq_api_key: str = ""


class TtsSampleRequest(BaseModel):
    target_lang: str = "my"
    profile: str = "male_normal"
    text: str = ""


class ScenePayload(BaseModel):
    speaker: str = "Speaker 1"
    text: str
    videoStartSec: float = 0
    durationSec: float = 4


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
    zoom: bool = True
    color_grade: bool = True


class ViralKitRequest(BaseModel):
    scenes: list[ScenePayload]
    target_lang: str = "my"
    gemini_api_key: str = ""
    groq_api_key: str = ""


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
    }


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job expired or server restarted")
    return job


# Video News Endpoint (Dailymotion Video API + YouTube yt-dlp Search)
@app.get("/api/video-news")
async def get_video_news(date: str = Query(default=datetime.utcnow().strftime("%Y-%m-%d")), category: str = Query(default="all")):
    topic = NEWS_TOPICS.get(category, NEWS_TOPICS["all"])
    q = topic["q"]
    dm_chan = topic["dm_chan"]
    videos = []

    # 1. Dailymotion Real Video News Search
    try:
        params = {
            "fields": "id,title,thumbnail_360_url,duration,url,created_time,owner.screenname",
            "search": q,
            "sort": "recent",
            "limit": 10,
        }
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
                        videos.append({
                            "id": v["id"],
                            "title": v.get("title", "News Video"),
                            "thumbnail": v.get("thumbnail_360_url") or "",
                            "duration": int(v.get("duration") or 0),
                            "source": v.get("owner.screenname") or "Dailymotion News",
                            "video_url": v["url"],
                            "platform": "Dailymotion",
                        })
    except Exception:
        pass

    # 2. YouTube Video News Search via yt-dlp flat extract (if needed)
    if len(videos) < 6:
        def yt_search():
            out = []
            try:
                opts = {"quiet": True, "extract_flat": True, "skip_download": True}
                with yt_dlp.YoutubeDL(opts) as ydl:
                    info = ydl.extract_info(f"ytsearch6:{q} {date}", download=False)
                    for e in (info or {}).get("entries", []):
                        vid = e.get("id")
                        if vid:
                            out.append({
                                "id": vid,
                                "title": e.get("title", "YouTube News"),
                                "thumbnail": f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg",
                                "duration": int(e.get("duration") or 0),
                                "source": e.get("uploader") or "YouTube News",
                                "video_url": f"https://www.youtube.com/watch?v={vid}",
                                "platform": "YouTube",
                            })
            except Exception:
                pass
            return out

        yt_items = await asyncio.to_thread(yt_search)
        videos.extend(yt_items)

    return {"date": date, "category": category, "videos": videos[:12]}


@app.post("/api/translate-news")
async def translate_news(req: TranslateNewsRequest):
    g_key = req.gemini_api_key.strip() or os.environ.get("GEMINI_API_KEY", "")
    q_key = req.groq_api_key.strip() or os.environ.get("GROQ_API_KEY", "")
    if not g_key and not q_key:
        raise HTTPException(status_code=400, detail="Gemini သို့မဟုတ် Groq Key ထည့်ပါ")
    out_lang = TARGET_LANGS.get(req.target_lang, TARGET_LANGS["my"])["name"]
    numbered = NL.join([f"{i+1}. {t}" for i, t in enumerate(req.titles[:12])])
    prompt = f"Translate these {len(req.titles[:12])} video news titles into natural {out_lang}. Return JSON {{\"translations\": [...]}}:" + NL + numbered
    if g_key:
        try:
            res = genai.Client(api_key=g_key).models.generate_content(model="gemini-4-hydrogen", contents=prompt, config=types.GenerateContentConfig(response_mime_type="application/json"))
            return json.loads(res.text)
        except Exception:
            if not q_key:
                raise HTTPException(status_code=500, detail="Gemini Error")
    async with httpx.AsyncClient(timeout=30) as hc:
        res = await hc.post("https://api.groq.com/openai/v1/chat/completions", headers={"Authorization": f"Bearer {q_key}", "Content-Type": "application/json"}, json={"model": "openai/gpt-oss-120b", "response_format": {"type": "json_object"}, "messages": [{"role": "user", "content": prompt}]})
        return json.loads(res.json()["choices"][0]["message"]["content"])


# Background Job 1: Link Auto-Download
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
                "noplaylist": True, "writesubtitles": True, "writeautomaticsub": True, "subtitlesformat": "srt/vtt",
                "http_headers": {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}, "quiet": True,
            }
            if has_ffmpeg:
                opts["merge_output_format"] = "mp4"
            if cookie_path:
                opts["cookiefile"] = cookie_path
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=True)
                return {"title": info.get("title", "Video"), "extractor": info.get("extractor_key", "Video")}

        meta = await asyncio.to_thread(do_dl)
        set_job(job_id, 85, "Video ဖိုင်ကို ပြင်ဆင်နေပါသည်...")
        video_file = next((os.path.basename(os.path.join(DOWNLOAD_DIR, f"{job_id}.{ext}")) for ext in ["mp4", "webm", "mkv", "mov"] if os.path.exists(os.path.join(DOWNLOAD_DIR, f"{job_id}.{ext}"))), None)
        if not video_file:
            raise RuntimeError("Video ဖိုင် ရှာမတွေ့ပါ")

        sub_text = ""
        subs = glob.glob(os.path.join(DOWNLOAD_DIR, f"{job_id}*.srt")) + glob.glob(os.path.join(DOWNLOAD_DIR, f"{job_id}*.vtt"))
        if subs:
            with open(subs[0], "r", encoding="utf-8", errors="ignore") as sf:
                sub_text = sf.read()[:30000]

        set_job(job_id, 100, "Download ပြီးစီးပါပြီ!", "done", {"title": meta["title"], "platform": meta["extractor"], "video_url": f"/downloads/{video_file}", "subtitle_text": sub_text})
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


# Background Job 2: Chunked Audio Listening & Full Video Script (Any Video Length!)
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


async def groq_generate_json(prompt: str, groq_key: str) -> dict:
    async with httpx.AsyncClient(timeout=60) as hc:
        res = await hc.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
            json={
                "model": "openai/gpt-oss-120b",
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": "Return valid JSON with keys 'speakers' (list of speaker_id, role_desc, auto_profile) and 'scenes' (list of speaker, videoStartSec, durationSec, original_line, text). auto_profile must be one of: male_normal, male_deep, male_young, female_normal, female_young, female_mature, child_high."},
                    {"role": "user", "content": prompt},
                ],
            },
        )
        if res.status_code != 200:
            raise RuntimeError(f"Groq Error: {res.text}")
        return json.loads(res.json()["choices"][0]["message"]["content"])


async def _bg_analyze_video(job_id: str, g_key: str, q_key: str, recap_mode: str, source_lang: str, target_lang: str, model: str, local_video: str | None, server_video_path: str, transcript_hint: str):
    out_lang_name = TARGET_LANGS.get(target_lang, TARGET_LANGS["my"])["name"]
    full_audio = None
    chunk_files = []

    try:
        if local_video and os.path.exists(local_video) and shutil.which("ffmpeg"):
            set_job(job_id, 15, "Video ထဲမှ အသံအားလုံးကို ခွဲထုတ်နေပါသည်...")
            full_audio = os.path.join(UPLOAD_DIR, f"{job_id}_full.mp3")
            await asyncio.to_thread(
                subprocess.run,
                ["ffmpeg", "-y", "-i", local_video, "-vn", "-ac", "1", "-ar", "16000", "-b:a", "16k", full_audio],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
            if os.path.exists(full_audio) and os.path.getsize(full_audio) > 500:
                set_job(job_id, 22, "Video ရှည်လျားမှုအလိုက် ၅ မိနစ်စီ အပိုင်းများ ခွဲနေပါသည်...")
                chunk_pattern = os.path.join(UPLOAD_DIR, f"{job_id}_chunk_%03d.mp3")
                await asyncio.to_thread(
                    subprocess.run,
                    ["ffmpeg", "-y", "-i", full_audio, "-f", "segment", "-segment_time", "300", "-reset_timestamps", "1", "-c", "copy", chunk_pattern],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                )
                chunk_files = sorted(glob.glob(os.path.join(UPLOAD_DIR, f"{job_id}_chunk_*.mp3")))
                if not chunk_files:
                    chunk_files = [full_audio]

        all_speakers_map: dict[str, dict] = {}
        all_scenes: list[dict] = []
        ai_provider = "Gemini"

        mode_instruction = {
            "story": f"Create a complete Story Recap narrated by 'Narrator' covering ALL events in engaging {out_lang_name}.",
            "dubbing": f"Listen carefully and translate ALL dialogues into natural spoken {out_lang_name} labelled as Speaker 1, Speaker 2, Speaker 3.",
            "character": f"Listen carefully to ALL dialogues, identify Speaker 1, Speaker 2, Speaker 3 with gender/age auto_profile, and translate every key dialogue into natural spoken {out_lang_name}.",
        }.get(recap_mode, f"Identify speakers and translate into {out_lang_name}.")

        if chunk_files:
            total_chunks = len(chunk_files)
            for idx, cpath in enumerate(chunk_files):
                chunk_offset = idx * 300
                base_pct = 25 + int((idx / total_chunks) * 70)
                whisper_text = ""

                if q_key and os.path.getsize(cpath) < 24 * 1024 * 1024:
                    set_job(job_id, base_pct + 2, f"အပိုင်း ({idx+1}/{total_chunks}) စကားသံများကို နားထောင်နေပါသည်...")
                    whisper_text = await groq_transcribe(cpath, q_key)

                set_job(job_id, base_pct + int(35 / total_chunks), f"အပိုင်း ({idx+1}/{total_chunks}) {out_lang_name} Script ထုတ်နေပါသည်...")

                known_sp = ", ".join(all_speakers_map.keys()) if all_speakers_map else "Speaker 1, Speaker 2"
                prompt = (
                    f"Audio Part {idx+1} of {total_chunks} (relative timestamps 0s to 300s).\n"
                    f"Original speech language: {source_lang}. Target output language: {out_lang_name}.\n"
                    f"Existing speaker IDs to keep consistent: {known_sp}.\n"
                    f"Task: {mode_instruction}\n"
                    f"Cover the ENTIRE part from start to finish with accurate relative videoStartSec (0-300), durationSec (3-8), speaker, original_line, and text strictly in {out_lang_name}.\n"
                    + (f"Transcript:{NL}{whisper_text[:15000]}{NL}" if whisper_text else "")
                )

                part_dict = None
                if g_key:
                    try:
                        client = genai.Client(api_key=g_key)
                        contents = [prompt]
                        if not whisper_text:
                            with open(cpath, "rb") as af:
                                audio_bytes = af.read()
                            contents = [types.Part.from_bytes(data=audio_bytes, mime_type="audio/mpeg"), prompt]
                        res = await asyncio.to_thread(
                            lambda: client.models.generate_content(
                                model=model, contents=contents,
                                config=types.GenerateContentConfig(response_mime_type="application/json", response_schema=VideoAnalysisOutput),
                            )
                        )
                        part_dict = VideoAnalysisOutput.model_validate_json(res.text).model_dump()
                    except Exception as ge:
                        if not q_key:
                            raise RuntimeError(f"Gemini Error: {str(ge)}")

                if part_dict is None and q_key:
                    ai_provider = "Groq (Backup AI)"
                    part_dict = await groq_generate_json(prompt, q_key)

                for sp in part_dict.get("speakers", []):
                    sid = sp.get("speaker_id", "Speaker 1")
                    if sid not in all_speakers_map:
                        all_speakers_map[sid] = sp

                for sc in part_dict.get("scenes", []):
                    sc["videoStartSec"] = int(sc.get("videoStartSec", 0)) + chunk_offset
                    all_scenes.append(sc)
        else:
            # Transcript-only fallback
            set_job(job_id, 55, f"{out_lang_name} Script ထုတ်နေပါသည်...")
            prompt = f"Original language: {source_lang}. Output language: {out_lang_name}. Task: {mode_instruction} Cover ALL content:{NL}{transcript_hint[:20000]}"
            part_dict = None
            if g_key:
                res = await asyncio.to_thread(
                    lambda: genai.Client(api_key=g_key).models.generate_content(
                        model=model, contents=[prompt],
                        config=types.GenerateContentConfig(response_mime_type="application/json", response_schema=VideoAnalysisOutput),
                    )
                )
                part_dict = VideoAnalysisOutput.model_validate_json(res.text).model_dump()
            elif q_key:
                ai_provider = "Groq"
                part_dict = await groq_generate_json(prompt, q_key)
            for sp in part_dict.get("speakers", []):
                all_speakers_map[sp["speaker_id"]] = sp
            all_scenes = part_dict.get("scenes", [])

        final_speakers = list(all_speakers_map.values()) or [{"speaker_id": "Speaker 1", "role_desc": "Speaker", "auto_profile": "male_normal"}]
        set_job(job_id, 100, "100% ပြီးစီးပါပြီ! Script အားလုံး ထွက်ပေါ်လာပါပြီ", "done", {
            "speakers": final_speakers,
            "scenes": all_scenes,
            "server_video_url": server_video_path,
            "ai_provider": ai_provider,
        })
    except Exception as e:
        set_job(job_id, 0, "Script ထုတ်ရာတွင် Error ဖြစ်ပါသည်", "error", error=str(e))
    finally:
        for p in chunk_files + ([full_audio] if full_audio else []):
            if p and os.path.exists(p):
                os.remove(p)


@app.post("/api/jobs/analyze")
async def start_analyze_job(
    gemini_api_key: str = Form(""),
    groq_api_key: str = Form(""),
    recap_mode: str = Form("character"),
    source_lang: str = Form("Auto Detect"),
    target_lang: str = Form("my"),
    model: str = Form("gemini-4-hydrogen"),
    server_video_path: str = Form(""),
    transcript_hint: str = Form(""),
    file: UploadFile | None = File(None),
):
    g_key = gemini_api_key.strip() or os.environ.get("GEMINI_API_KEY", "")
    q_key = groq_api_key.strip() or os.environ.get("GROQ_API_KEY", "")
    if not g_key and not q_key:
        raise HTTPException(status_code=400, detail="API Keys ထဲတွင် Gemini သို့မဟုတ် Groq Key ထည့်ပါ")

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

    set_job(job_id, 10, "Video ဖိုင်ကို လက်ခံရရှိပြီး စတင်နားထောင်နေပါသည်...")
    asyncio.create_task(_bg_analyze_video(job_id, g_key, q_key, recap_mode, source_lang, target_lang, model, local_video, saved_server_url, transcript_hint))
    return {"job_id": job_id}


# Background Job 3: Parallel Voiceover Synthesis
async def _bg_render_dubbing(job_id: str, req: RenderAudioRequest):
    try:
        total = max(1, len(req.scenes))
        done_count = 0
        set_job(job_id, 10, f"အသံ {total} ခုကို ထုတ်လုပ်နေပါသည်...")

        async def synth_one(idx: int, sc: ScenePayload):
            nonlocal done_count
            prof_key = req.single_voice if req.recap_mode in ("story", "dubbing") else req.speaker_voices.get(sc.speaker, "male_normal")
            voice, pitch, rate = resolve_tts(req.target_lang, prof_key)
            seg_path = os.path.join(DOWNLOAD_DIR, f"{job_id}_seg_{idx}.mp3")
            await edge_tts.Communicate(sc.text.strip() or " ", voice=voice, rate=rate, pitch=pitch).save(seg_path)
            done_count += 1
            set_job(job_id, 10 + int((done_count / total) * 75), f"အသံ {done_count}/{total} ပြီးစီးပါပြီ...")
            return seg_path, get_media_duration(seg_path, sc.durationSec)

        results = await asyncio.gather(*[synth_one(i, sc) for i, sc in enumerate(req.scenes)])
        seg_files = [r[0] for r in results]
        durations = [round(r[1], 1) for r in results]

        set_job(job_id, 90, "အသံဖိုင်အားလုံးကို ပေါင်းစပ်နေပါသည်...")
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

        set_job(job_id, 100, "Voiceover MP3 ပြီးစီးပါပြီ!", "done", {"audio_url": f"/downloads/{out_mp3_name}", "scene_durations": durations})
    except Exception as e:
        set_job(job_id, 0, "Voiceover Error", "error", error=str(e))


@app.post("/api/jobs/render-voice")
async def start_render_voice_job(req: RenderAudioRequest):
    job_id = f"tts_{uuid.uuid4().hex[:8]}"
    set_job(job_id, 5, "Voiceover Job စတင်နေပါသည်...")
    asyncio.create_task(_bg_render_dubbing(job_id, req))
    return {"job_id": job_id}


# Background Job 4: Final MP4 Video Export
async def _bg_export_video(job_id: str, req: ExportVideoRequest):
    try:
        if not shutil.which("ffmpeg"):
            raise RuntimeError("Server တွင် FFmpeg မရှိပါ")
        src_video = os.path.join(DOWNLOAD_DIR, os.path.basename(req.server_video_path)) if req.server_video_path else ""
        if not src_video or not os.path.exists(src_video):
            raise RuntimeError("Step 1 မှ Video ဖိုင် အရင်တင်ပေးပါ")

        total = max(1, len(req.scenes))
        set_job(job_id, 15, "Voiceover အသံဖိုင်များကို ထုတ်နေပါသည်...")

        async def make_aud(idx: int, sc: ScenePayload):
            prof_key = req.single_voice if req.recap_mode in ("story", "dubbing") else req.speaker_voices.get(sc.speaker, "male_normal")
            voice, pitch, rate = resolve_tts(req.target_lang, prof_key)
            p = os.path.join(UPLOAD_DIR, f"{job_id}_a_{idx}.mp3")
            await edge_tts.Communicate(sc.text.strip() or " ", voice=voice, rate=rate, pitch=pitch).save(p)
            return p, max(2.0, get_media_duration(p, sc.durationSec))

        aud_results = await asyncio.gather(*[make_aud(i, sc) for i, sc in enumerate(req.scenes)])
        aud_files = [r[0] for r in aud_results]
        sync_durations = [r[1] for r in aud_results]

        w, h = (720, 1280) if req.ratio == "9:16" else (1080, 1080) if req.ratio == "1:1" else (1280, 720)
        filters = [f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}"]
        if req.zoom:
            filters.append("scale=iw*1.08:ih*1.08,crop=iw/1.08:ih/1.08")
        if req.flip:
            filters.append("hflip")
        if req.color_grade:
            filters.append("eq=contrast=1.08:saturation=1.15")
        vf_str = ",".join(filters)

        clip_files = []
        for idx, sc in enumerate(req.scenes):
            set_job(job_id, 30 + int((idx / total) * 50), f"Video အခန်း {idx+1}/{total} ကို ဖြတ်တောက်နေပါသည်...")
            cpath = os.path.join(UPLOAD_DIR, f"{job_id}_v_{idx}.mp4")
            dur = sync_durations[idx]
            cmd = ["ffmpeg", "-y", "-ss", str(max(0, int(sc.videoStartSec))), "-i", src_video, "-t", f"{dur:.2f}", "-vf", vf_str, "-r", "24", "-an", "-c:v", "libx264", "-preset", "ultrafast", cpath]
            await asyncio.to_thread(subprocess.run, cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if os.path.exists(cpath):
                clip_files.append(cpath)

        if not clip_files:
            raise RuntimeError("Video ဖြတ်တောက်၍မရပါ")

        set_job(job_id, 85, "Video နှင့် Voiceover ကို ပေါင်းစပ်နေပါသည်...")
        v_txt = os.path.join(UPLOAD_DIR, f"{job_id}_vlist.txt")
        a_txt = os.path.join(UPLOAD_DIR, f"{job_id}_alist.txt")
        merged_aud = os.path.join(UPLOAD_DIR, f"{job_id}_merged.mp3")
        out_mp4_name = f"{job_id}_recap_final.mp4"
        out_mp4_path = os.path.join(DOWNLOAD_DIR, out_mp4_name)

        with open(v_txt, "w") as f:
            for cf in clip_files:
                f.write(f"file '{os.path.abspath(cf)}'{NL}")
        with open(a_txt, "w") as f:
            for af in aud_files:
                f.write(f"file '{os.path.abspath(af)}'{NL}")

        await asyncio.to_thread(subprocess.run, ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", a_txt, "-c", "copy", merged_aud], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        await asyncio.to_thread(subprocess.run, ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", v_txt, "-i", merged_aud, "-c:v", "copy", "-c:a", "aac", "-shortest", out_mp4_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        for p in clip_files + aud_files + [v_txt, a_txt, merged_aud]:
            if os.path.exists(p):
                os.remove(p)

        if not os.path.exists(out_mp4_path):
            raise RuntimeError("MP4 Export မအောင်မြင်ပါ")
        set_job(job_id, 100, "Final MP4 Video Export ပြီးစီးပါပြီ!", "done", {"video_url": f"/downloads/{out_mp4_name}"})
    except Exception as e:
        set_job(job_id, 0, "Export Error", "error", error=str(e))


@app.post("/api/jobs/export-video")
async def start_export_video_job(req: ExportVideoRequest):
    job_id = f"exp_{uuid.uuid4().hex[:8]}"
    set_job(job_id, 5, "Video Export စတင်နေပါသည်...")
    asyncio.create_task(_bg_export_video(job_id, req))
    return {"job_id": job_id}


@app.post("/api/viral-kit")
async def generate_viral_kit(req: ViralKitRequest):
    g_key = req.gemini_api_key.strip() or os.environ.get("GEMINI_API_KEY", "")
    q_key = req.groq_api_key.strip() or os.environ.get("GROQ_API_KEY", "")
    if not g_key and not q_key:
        raise HTTPException(status_code=400, detail="Gemini သို့မဟုတ် Groq Key ထည့်ပါ")
    out_lang = TARGET_LANGS.get(req.target_lang, TARGET_LANGS["my"])["name"]
    script_sample = NL.join([s.text for s in req.scenes])[:4000]
    prompt = f"Based on this recap script, generate viral metadata strictly in {out_lang}. Return JSON with keys: 'titles' (5 clickable titles), 'hooks' (3 strong opening hooks), 'thumbnail_texts' (4 short punchy cover texts), 'hashtags' (10 hashtags string):" + NL + script_sample
    if g_key:
        try:
            res = genai.Client(api_key=g_key).models.generate_content(model="gemini-4-hydrogen", contents=prompt, config=types.GenerateContentConfig(response_mime_type="application/json"))
            return json.loads(res.text)
        except Exception:
            if not q_key:
                raise HTTPException(status_code=500, detail="Gemini Error")
    async with httpx.AsyncClient(timeout=30) as hc:
        res = await hc.post("https://api.groq.com/openai/v1/chat/completions", headers={"Authorization": f"Bearer {q_key}", "Content-Type": "application/json"}, json={"model": "openai/gpt-oss-120b", "response_format": {"type": "json_object"}, "messages": [{"role": "user", "content": prompt}]})
        return json.loads(res.json()["choices"][0]["message"]["content"])


@app.post("/api/tts-sample")
async def tts_sample(req: TtsSampleRequest):
    voice, pitch, rate = resolve_tts(req.target_lang, req.profile)
    spoken = req.text.strip() or TARGET_LANGS.get(req.target_lang, TARGET_LANGS["my"])["sample"]
    fname = f"test_{uuid.uuid4().hex[:6]}.mp3"
    await edge_tts.Communicate(spoken[:250], voice=voice, rate=rate, pitch=pitch).save(os.path.join(DOWNLOAD_DIR, fname))
    return {"audio_url": f"/downloads/{fname}"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
