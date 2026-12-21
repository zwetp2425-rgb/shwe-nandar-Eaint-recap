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

# Background Job Store (Tracks %, step message, and results)
JOBS: dict[str, dict] = {}

TARGET_LANGS = {
    "my": {"name": "Myanmar (Burmese Unicode)", "male": "my-MM-ThihaNeural", "female": "my-MM-NilarNeural", "sample": "မင်္ဂလာပါ ဇာတ်လမ်းအကျဉ်းချုပ်မှ ကြိုဆိုပါတယ်"},
    "en": {"name": "English", "male": "en-US-GuyNeural", "female": "en-US-JennyNeural", "sample": "Hello, welcome to this movie recap."},
    "th": {"name": "Thai (ไทย)", "male": "th-TH-NiwatNeural", "female": "th-TH-PremwadeeNeural", "sample": "สวัสดีครับ ยินดีต้อนรับสู่สรุปหนังครับ"},
    "zh": {"name": "Chinese (Simplified)", "male": "zh-CN-YunxiNeural", "female": "zh-CN-XiaoxiaoNeural", "sample": "你好，欢迎来到电影解说。"},
    "ja": {"name": "Japanese", "male": "ja-JP-KeitaNeural", "female": "ja-JP-NanamiNeural", "sample": "こんにちは、映画の要約へようこそ。"},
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

CATEGORY_QUERIES = {
    "all": "world news OR football OR movies OR technology",
    "movies": "movies OR cinema OR box office OR Hollywood",
    "world": "world politics OR international news OR diplomacy",
    "football": "football OR Premier League OR Champions League",
    "short-drama": "Korean drama OR Asian drama OR Chinese drama",
    "anime": "anime OR manga news",
    "tech-ai": "artificial intelligence OR OpenAI OR Google tech",
    "finance": "stock market OR economy OR crypto news",
    "combat-sports": "UFC OR MMA OR boxing match",
}


def set_job(job_id: str, percent: int, step: str, status: str = "running", result=None, error: str = ""):
    if len(JOBS) > 40:
        oldest = list(JOBS.keys())[:10]
        for k in oldest:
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
            if val > 0.5:
                return val
        except Exception:
            pass
    return fallback


class LinkRequest(BaseModel):
    url: str
    cookies_text: str = ""


class BriefDownloadRequest(BaseModel):
    title: str
    hook: str = ""
    source: str = ""
    url: str = ""


class TranslateNewsRequest(BaseModel):
    titles: list[str]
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
    orig_vol: float = 0.1
    bgm_vol: float = 0.0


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


def fetch_rss_news(date_str: str, category: str, limit: int = 20):
    topic = CATEGORY_QUERIES.get(category, CATEGORY_QUERIES["all"])
    try:
        dt = datetime.strptime(date_str, "%Y-%m-%d")
        next_dt = dt + timedelta(days=1)
        is_today = dt.date() >= datetime.utcnow().date()
        date_filter = "when:1d" if is_today else f"after:{dt.strftime('%Y-%m-%d')} before:{next_dt.strftime('%Y-%m-%d')}"
    except ValueError:
        date_filter = "when:1d"

    full_q = urllib.parse.quote(f"({topic}) {date_filter}")
    rss_url = f"https://news.google.com/rss/search?q={full_q}&hl=en-US&gl=US&ceid=US:en"
    req = urllib.request.Request(rss_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        root = ET.fromstring(resp.read())

    items = []
    for idx, item in enumerate(root.findall("./channel/item")[:limit]):
        raw_title = item.findtext("title") or "News Update"
        link = item.findtext("link") or ""
        pub_date = item.findtext("pubDate") or ""
        source_el = item.find("source")
        source_name = source_el.text if source_el is not None and source_el.text else "Google News"
        clean_title = raw_title.rsplit(" - ", 1)[0].strip() if " - " in raw_title else raw_title
        items.append({
            "id": f"news-{idx}-{uuid.uuid4().hex[:5]}",
            "category": category if category != "all" else "world",
            "titleEn": clean_title,
            "hookMy": f"[{source_name}] {clean_title} ({pub_date[:16]})",
            "sourceName": source_name,
            "articleUrl": link,
        })
    return items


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
        "pixabay": bool(os.environ.get("PIXABAY_API_KEY")),
    }


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found or server restarted")
    return job


@app.get("/api/movie-lookup")
async def movie_lookup(query: str):
    q = query.strip()
    if not q:
        raise HTTPException(status_code=400, detail="ရုပ်ရှင်/စီးရီး နာမည် ထည့်ပါ")
    async with httpx.AsyncClient(timeout=10) as hc:
        it_task = hc.get("https://itunes.apple.com/search", params={"term": q, "entity": "movie", "limit": 2})
        tv_task = hc.get("https://api.tvmaze.com/search/shows", params={"q": q})
        it_res, tv_res = await asyncio.gather(it_task, tv_task, return_exceptions=True)

        if not isinstance(it_res, Exception) and it_res.status_code == 200:
            movies = it_res.json().get("results", [])
            if movies:
                m = movies[0]
                poster = (m.get("artworkUrl100") or "").replace("100x100bb", "400x400bb")
                return {"title": m.get("trackName", q), "year": (m.get("releaseDate") or "")[:4], "overview": m.get("longDescription") or "", "poster_url": poster, "cast": [{"actor": m.get("artistName", ""), "character": "Director"}], "source": "iTunes"}

        if not isinstance(tv_res, Exception) and tv_res.status_code == 200:
            shows = tv_res.json()
            if shows:
                show = shows[0]["show"]
                cast_list = []
                try:
                    c_res = await hc.get(f"https://api.tvmaze.com/shows/{show['id']}/cast")
                    if c_res.status_code == 200:
                        cast_list = [{"actor": c.get("person", {}).get("name", ""), "character": c.get("character", {}).get("name", "")} for c in c_res.json()[:6]]
                except Exception:
                    pass
                summary = re.sub(r"<[^>]+>", "", show.get("summary") or "")
                return {"title": show.get("name", q), "year": (show.get("premiered") or "")[:4], "overview": summary, "poster_url": (show.get("image") or {}).get("medium", ""), "cast": cast_list, "source": "TVmaze"}
    raise HTTPException(status_code=404, detail="ရှာမတွေ့ပါ")


@app.get("/api/stock-video")
async def pixabay_search(query: str, api_key: str = ""):
    key = api_key.strip() or os.environ.get("PIXABAY_API_KEY", "")
    if not key:
        raise HTTPException(status_code=400, detail="Pixabay API Key ထည့်ပါ")
    async with httpx.AsyncClient(timeout=10) as hc:
        res = await hc.get("https://pixabay.com/api/videos/", params={"key": key, "q": query, "per_page": 6})
        if res.status_code != 200:
            raise HTTPException(status_code=res.status_code, detail="Pixabay Error")
        clips = []
        for v in res.json().get("hits", []):
            vids = v.get("videos", {})
            chosen = vids.get("medium") or vids.get("small") or {}
            if chosen.get("url"):
                clips.append({"id": v["id"], "duration": v.get("duration", 10), "image": chosen.get("thumbnail") or "", "video_url": chosen["url"]})
        return {"clips": clips}


@app.get("/api/brief")
async def get_daily_brief(date: str = Query(default=datetime.utcnow().strftime("%Y-%m-%d")), category: str = Query(default="all"), limit: int = Query(default=20, le=50)):
    try:
        return {"date": date, "category": category, "items": await asyncio.to_thread(fetch_rss_news, date, category, limit)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/translate-news")
async def translate_news(req: TranslateNewsRequest):
    g_key = req.gemini_api_key.strip() or os.environ.get("GEMINI_API_KEY", "")
    q_key = req.groq_api_key.strip() or os.environ.get("GROQ_API_KEY", "")
    if not g_key and not q_key:
        raise HTTPException(status_code=400, detail="Gemini သို့မဟုတ် Groq Key ထည့်ပါ")
    numbered = NL.join([f"{i+1}. {t}" for i, t in enumerate(req.titles[:16])])
    prompt = f"Translate these {len(req.titles[:16])} headlines into natural Myanmar Unicode. Return JSON {{\"translations\": [...]}}:" + NL + numbered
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


@app.post("/api/brief/download")
async def download_brief_pack(req: BriefDownloadRequest):
    job_id = str(uuid.uuid4())[:8]
    has_mm = bool(re.search(r"[\u1000-\u109F]", req.title + req.hook))
    voice = "my-MM-ThihaNeural" if has_mm else "en-US-GuyNeural"
    mp3_path = os.path.join(DOWNLOAD_DIR, f"{job_id}_voice.mp3")
    txt_path = os.path.join(DOWNLOAD_DIR, f"{job_id}_script.txt")
    zip_name = f"{job_id}_news_pack.zip"
    await edge_tts.Communicate(f"{req.title}. {req.hook}", voice=voice).save(mp3_path)
    with open(txt_path, "w", encoding="utf-8") as tf:
        tf.write(f"{req.title}{NL}{NL}{req.hook}{NL}{NL}Source: {req.source}{NL}{req.url}")
    with zipfile.ZipFile(os.path.join(DOWNLOAD_DIR, zip_name), "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(mp3_path, arcname="news_voiceover.mp3")
        zf.write(txt_path, arcname="news_script.txt")
    return {"zip_url": f"/downloads/{zip_name}"}


# Background Job 1: Link Auto-Download (Bilibili / RedNote / YouTube)
async def _bg_download_link(job_id: str, url: str, cookies_text: str):
    cookie_path = ""
    try:
        set_job(job_id, 20, "Link ကို စစ်ဆေးပြီး Download ဆွဲနေပါသည်...")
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
        set_job(job_id, 85, "Video ဖိုင်နှင့် Subtitle ကို ပြင်ဆင်နေပါသည်...")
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
    set_job(job_id, 10, "Download စတင်နေပါသည်...")
    asyncio.create_task(_bg_download_link(job_id, req.url.strip(), req.cookies_text))
    return {"job_id": job_id}


# Background Job 2: Fast AI Video Audio Analysis + Script (with % Progress!)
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
        return NL.join([f"[{int(s['start'])}s-{int(s['end'])}s] {s['text'].strip()}" for s in segs[:100]])


async def groq_generate_json(prompt: str, groq_key: str) -> dict:
    async with httpx.AsyncClient(timeout=45) as hc:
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


async def _bg_analyze_video(job_id: str, g_key: str, q_key: str, recap_mode: str, source_lang: str, target_lang: str, model: str, scene_count: int, local_video: str | None, server_video_path: str, transcript_hint: str, movie_context: str):
    temp_audio = None
    uploaded_gemini = None
    out_lang_name = TARGET_LANGS.get(target_lang, TARGET_LANGS["my"])["name"]
    try:
        audio_target = None
        if local_video and os.path.exists(local_video):
            set_job(job_id, 25, "Video ထဲမှ အသံဖိုင်ကို အမြန်ခွဲထုတ်နေပါသည်...")
            audio_target = local_video
            if shutil.which("ffmpeg"):
                temp_audio = os.path.join(UPLOAD_DIR, f"{job_id}_fast.mp3")
                await asyncio.to_thread(
                    subprocess.run,
                    ["ffmpeg", "-y", "-i", local_video, "-vn", "-ac", "1", "-ar", "16000", "-b:a", "16k", temp_audio],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                )
                if os.path.exists(temp_audio) and os.path.getsize(temp_audio) > 500:
                    audio_target = temp_audio

        whisper_text = ""
        if audio_target and q_key and os.path.getsize(audio_target) < 24 * 1024 * 1024:
            set_job(job_id, 45, "Groq Whisper ဖြင့် စကားပြောများကို နားထောင်နေပါသည်...")
            whisper_text = await groq_transcribe(audio_target, q_key)

        set_job(job_id, 65, f"AI က {out_lang_name} Script နှင့် Speaker 1, 2, 3 ခွဲရေးနေပါသည်...")
        mode_instruction = {
            "story": f"Create a Story Recap narrated by a single 'Narrator' telling the story in engaging {out_lang_name}.",
            "dubbing": f"Translate dialogues into natural spoken {out_lang_name} labelled as Speaker 1, Speaker 2, Speaker 3.",
            "character": f"Identify distinct characters as Speaker 1, Speaker 2, Speaker 3, match each speaker's gender/age to auto_profile, and translate dialogues into natural spoken {out_lang_name}.",
        }.get(recap_mode, f"Identify speakers and translate into {out_lang_name}.")

        parts = [
            f"Original video speech language: {source_lang}.",
            f"Output script target language: {out_lang_name}.",
            f"Task: {mode_instruction}",
            f"Output {scene_count} chronological scenes with videoStartSec, durationSec (4-6), speaker, original_line, and natural spoken text strictly in {out_lang_name}.",
        ]
        if movie_context:
            parts.append("Movie Info: " + movie_context)
        if whisper_text:
            parts.append("Whisper Audio Transcript: " + whisper_text[:12000])
        if transcript_hint:
            parts.append("Additional Transcript: " + transcript_hint[:8000])
        prompt = NL.join(parts)

        result_dict = None
        ai_provider = "Gemini"

        if g_key:
            try:
                client = genai.Client(api_key=g_key)
                contents = [prompt]
                if audio_target and not whisper_text:
                    fsize = os.path.getsize(audio_target)
                    if fsize <= 14 * 1024 * 1024:
                        set_job(job_id, 72, "Gemini AI ထံ အသံဖိုင် တိုက်ရိုက်ပို့နေပါသည် (Fast Mode)...")
                        with open(audio_target, "rb") as af:
                            audio_bytes = af.read()
                        mime = "audio/mpeg" if audio_target.endswith(".mp3") else "video/mp4"
                        contents = [types.Part.from_bytes(data=audio_bytes, mime_type=mime), prompt]
                    else:
                        set_job(job_id, 70, "ဖိုင်ကြီးနေ၍ Gemini Cloud သို့ Upload တင်နေပါသည်...")
                        uploaded_gemini = await asyncio.to_thread(client.files.upload, file=audio_target)
                        while getattr(uploaded_gemini.state, "name", str(uploaded_gemini.state)) == "PROCESSING":
                            await asyncio.sleep(2)
                            uploaded_gemini = await asyncio.to_thread(client.files.get, name=uploaded_gemini.name)
                        contents = [uploaded_gemini, prompt]

                def call_gemini():
                    return client.models.generate_content(
                        model=model, contents=contents,
                        config=types.GenerateContentConfig(response_mime_type="application/json", response_schema=VideoAnalysisOutput),
                    )
                res = await asyncio.to_thread(call_gemini)
                result_dict = VideoAnalysisOutput.model_validate_json(res.text).model_dump()
            except Exception as ge:
                if not q_key:
                    raise RuntimeError(f"Gemini Error: {str(ge)}")

        if result_dict is None and q_key:
            ai_provider = "Groq (Backup AI)"
            set_job(job_id, 82, "Groq Backup AI ဖြင့် Script ပြန်ထုတ်နေပါသည်...")
            result_dict = await groq_generate_json(prompt, q_key)

        result_dict["server_video_url"] = server_video_path
        result_dict["ai_provider"] = ai_provider
        set_job(job_id, 100, "Script ထုတ်လုပ်မှု ပြီးစီးပါပြီ!", "done", result_dict)
    except Exception as e:
        set_job(job_id, 0, "Script ထုတ်ရာတွင် Error ဖြစ်ပါသည်", "error", error=str(e))
    finally:
        if uploaded_gemini and g_key:
            try:
                genai.Client(api_key=g_key).files.delete(name=uploaded_gemini.name)
            except Exception:
                pass
        if temp_audio and os.path.exists(temp_audio):
            os.remove(temp_audio)


@app.post("/api/jobs/analyze")
async def start_analyze_job(
    gemini_api_key: str = Form(""),
    groq_api_key: str = Form(""),
    recap_mode: str = Form("character"),
    source_lang: str = Form("Auto Detect"),
    target_lang: str = Form("my"),
    model: str = Form("gemini-4-hydrogen"),
    scene_count: int = Form(6),
    server_video_path: str = Form(""),
    transcript_hint: str = Form(""),
    movie_context: str = Form(""),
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

    set_job(job_id, 12, "Video ဖိုင်ကို လက်ခံရရှိပြီး Background တွင် စတင်နေပါသည်...")
    asyncio.create_task(_bg_analyze_video(job_id, g_key, q_key, recap_mode, source_lang, target_lang, model, scene_count, local_video, saved_server_url, transcript_hint, movie_context))
    return {"job_id": job_id}


# Background Job 3: Fast Parallel Voiceover Synthesis (with % Progress!)
async def _bg_render_dubbing(job_id: str, req: RenderAudioRequest):
    seg_files = []
    try:
        total = max(1, len(req.scenes))
        done_count = 0
        set_job(job_id, 10, f"အသံ {total} ခုကို တစ်ပြိုင်နက်တည်း ထုတ်နေပါသည်...")

        async def synth_one(idx: int, sc: ScenePayload):
            nonlocal done_count
            prof_key = req.single_voice if req.recap_mode in ("story", "dubbing") else req.speaker_voices.get(sc.speaker, "male_normal")
            voice, pitch, rate = resolve_tts(req.target_lang, prof_key)
            seg_path = os.path.join(DOWNLOAD_DIR, f"{job_id}_seg_{idx}.mp3")
            await edge_tts.Communicate(sc.text.strip() or " ", voice=voice, rate=rate, pitch=pitch).save(seg_path)
            done_count += 1
            pct = 10 + int((done_count / total) * 75)
            set_job(job_id, pct, f"အသံဖိုင် {done_count}/{total} ပြီးစီးပါပြီ...")
            return seg_path, get_media_duration(seg_path, sc.durationSec)

        results = await asyncio.gather(*[synth_one(i, sc) for i, sc in enumerate(req.scenes)])
        seg_files = [r[0] for r in results]
        durations = [round(r[1], 1) for r in results]

        set_job(job_id, 90, "အသံဖိုင်အားလုံးကို တစ်ဆက်တည်း ပေါင်းစပ်နေပါသည်...")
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
        set_job(job_id, 0, "Voiceover ထုတ်ရာတွင် Error ဖြစ်ပါသည်", "error", error=str(e))


@app.post("/api/jobs/render-voice")
async def start_render_voice_job(req: RenderAudioRequest):
    job_id = f"tts_{uuid.uuid4().hex[:8]}"
    set_job(job_id, 5, "Voiceover Background Job စတင်နေပါသည်...")
    asyncio.create_task(_bg_render_dubbing(job_id, req))
    return {"job_id": job_id}


# Background Job 4: Final Copyright-Safe MP4 Video Export (with Audio-Video Sync & % Progress!)
async def _bg_export_video(job_id: str, req: ExportVideoRequest):
    try:
        if not shutil.which("ffmpeg"):
            raise RuntimeError("Server တွင် FFmpeg မရှိပါ")
        src_video = os.path.join(DOWNLOAD_DIR, os.path.basename(req.server_video_path)) if req.server_video_path else ""
        if not src_video or not os.path.exists(src_video):
            raise RuntimeError("Step 1 မှ Video ဖိုင် အရင်တင်ပေးပါ")

        total = max(1, len(req.scenes))
        set_job(job_id, 15, "Voiceover အသံဖိုင်များကို Video နှင့် ချိန်ကိုက်ထုတ်နေပါသည်...")

        async def make_aud(idx: int, sc: ScenePayload):
            prof_key = req.single_voice if req.recap_mode in ("story", "dubbing") else req.speaker_voices.get(sc.speaker, "male_normal")
            voice, pitch, rate = resolve_tts(req.target_lang, prof_key)
            p = os.path.join(UPLOAD_DIR, f"{job_id}_a_{idx}.mp3")
            await edge_tts.Communicate(sc.text.strip() or " ", voice=voice, rate=rate, pitch=pitch).save(p)
            return p, max(2.0, get_media_duration(p, sc.durationSec))

        aud_results = await asyncio.gather(*[make_aud(i, sc) for i, sc in enumerate(req.scenes)])
        aud_files = [r[0] for r in aud_results]
        sync_durations = [r[1] for r in aud_results]

        # Build FFmpeg Video Filter (16:9 or 9:16 + Zoom + Mirror + Color)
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
            set_job(job_id, 30 + int((idx / total) * 50), f"Video အခန်း {idx+1}/{total} ကို Fair-Use Filter ဖြင့် ဖြတ်နေပါသည်...")
            cpath = os.path.join(UPLOAD_DIR, f"{job_id}_v_{idx}.mp4")
            dur = sync_durations[idx]
            cmd = [
                "ffmpeg", "-y", "-ss", str(max(0, int(sc.videoStartSec))), "-i", src_video,
                "-t", f"{dur:.2f}", "-vf", vf_str, "-r", "24", "-an",
                "-c:v", "libx264", "-preset", "ultrafast", cpath
            ]
            await asyncio.to_thread(subprocess.run, cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if os.path.exists(cpath):
                clip_files.append(cpath)

        if not clip_files:
            raise RuntimeError("Video အခန်းများ ဖြတ်တောက်၍မရပါ")

        set_job(job_id, 85, "Video နှင့် Voiceover အသံကို ပေါင်းစပ် Export ထုတ်နေပါသည်...")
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
    set_job(job_id, 5, "Final Video Export Background Job စတင်နေပါသည်...")
    asyncio.create_task(_bg_export_video(job_id, req))
    return {"job_id": job_id}


# Viral Title, Opening Hook, Thumbnail Text & Hashtags Generator
@app.post("/api/viral-kit")
async def generate_viral_kit(req: ViralKitRequest):
    g_key = req.gemini_api_key.strip() or os.environ.get("GEMINI_API_KEY", "")
    q_key = req.groq_api_key.strip() or os.environ.get("GROQ_API_KEY", "")
    if not g_key and not q_key:
        raise HTTPException(status_code=400, detail="Gemini သို့မဟုတ် Groq Key ထည့်ပါ")
    out_lang = TARGET_LANGS.get(req.target_lang, TARGET_LANGS["my"])["name"]
    script_sample = NL.join([s.text for s in req.scenes])[:4000]
    prompt = f"Based on this recap script, generate viral metadata strictly in {out_lang}. Return JSON with keys: 'titles' (5 clickable video titles), 'hooks' (3 strong 3-second opening hooks), 'thumbnail_texts' (4 short punchy 2-4 word cover texts), 'hashtags' (10 viral hashtags string):" + NL + script_sample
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
