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

DOWNLOAD_DIR = "downloads"
UPLOAD_DIR = "uploads"
os.makedirs(DOWNLOAD_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)
app.mount("/downloads", StaticFiles(directory=DOWNLOAD_DIR), name="downloads")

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


def resolve_tts(target_lang: str, profile: str):
    cfg = TARGET_LANGS.get(target_lang, TARGET_LANGS["my"])
    gender, pitch, rate = PROFILE_MODIFIERS.get(profile, ("male", "+0Hz", "+0%"))
    return cfg[gender], pitch, rate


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


def run_ytdlp(url: str, job_id: str, cookie_file: str = ""):
    has_ffmpeg = shutil.which("ffmpeg") is not None
    ydl_opts = {
        "outtmpl": os.path.join(DOWNLOAD_DIR, f"{job_id}.%(ext)s"),
        "format": "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/b" if has_ffmpeg else "b[ext=mp4]/b",
        "noplaylist": True,
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitlesformat": "srt/vtt",
        "http_headers": {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
        "quiet": True,
    }
    if has_ffmpeg:
        ydl_opts["merge_output_format"] = "mp4"
    if cookie_file and os.path.exists(cookie_file):
        ydl_opts["cookiefile"] = cookie_file

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        return {"title": info.get("title", "Video"), "extractor": info.get("extractor_key", "Video")}


@app.get("/")
def home():
    return FileResponse("index.html")


@app.get("/api/config-status")
def config_status():
    return {
        "gemini": bool(os.environ.get("GEMINI_API_KEY")),
        "groq": bool(os.environ.get("GROQ_API_KEY")),
        "pixabay": bool(os.environ.get("PIXABAY_API_KEY")),
    }


# Keyless Movie & Series Lookup (Apple iTunes + TVmaze — API Key မလိုပါ!)
@app.get("/api/movie-lookup")
async def movie_lookup(query: str):
    q = query.strip()
    if not q:
        raise HTTPException(status_code=400, detail="ရုပ်ရှင်/စီးရီး နာမည် ထည့်ပါ")

    async with httpx.AsyncClient(timeout=10) as hc:
        it_task = hc.get("https://itunes.apple.com/search", params={"term": q, "entity": "movie", "limit": 2})
        tv_task = hc.get("https://api.tvmaze.com/search/shows", params={"q": q})
        it_res, tv_res = await asyncio.gather(it_task, tv_task, return_exceptions=True)

        # 1. Apple iTunes Movie မှ တွေ့ရှိပါက
        if not isinstance(it_res, Exception) and it_res.status_code == 200:
            movies = it_res.json().get("results", [])
            if movies:
                m = movies[0]
                poster = (m.get("artworkUrl100") or "").replace("100x100bb", "400x400bb")
                return {
                    "title": m.get("trackName", q),
                    "year": (m.get("releaseDate") or "")[:4],
                    "overview": m.get("longDescription") or m.get("shortDescription") or "",
                    "poster_url": poster,
                    "cast": [{"actor": m.get("artistName", "Director"), "character": "Director"}],
                    "source": "Apple iTunes (Free)",
                }

        # 2. TVmaze Series/Drama/Anime မှ တွေ့ရှိပါက Cast ပါ ဆွဲယူခြင်း
        if not isinstance(tv_res, Exception) and tv_res.status_code == 200:
            shows = tv_res.json()
            if shows:
                show = shows[0]["show"]
                sid = show["id"]
                cast_list = []
                try:
                    c_res = await hc.get(f"https://api.tvmaze.com/shows/{sid}/cast")
                    if c_res.status_code == 200:
                        for c in c_res.json()[:6]:
                            cast_list.append({
                                "actor": c.get("person", {}).get("name", ""),
                                "character": c.get("character", {}).get("name", ""),
                            })
                except Exception:
                    pass
                summary = re.sub(r"<[^>]+>", "", show.get("summary") or "")
                return {
                    "title": show.get("name", q),
                    "year": (show.get("premiered") or "")[:4],
                    "overview": summary,
                    "poster_url": (show.get("image") or {}).get("medium", ""),
                    "cast": cast_list,
                    "source": "TVmaze (Free)",
                }

    raise HTTPException(status_code=404, detail="ရုပ်ရှင်/စီးရီး ရှာမတွေ့ပါ (English နာမည်ဖြင့် စမ်းကြည့်ပါ)")


# Pixabay Stock Video Search (Pexels အစား)
@app.get("/api/stock-video")
async def pixabay_search(query: str, api_key: str = ""):
    key = api_key.strip() or os.environ.get("PIXABAY_API_KEY", "")
    if not key:
        raise HTTPException(status_code=400, detail="Pixabay API Key ထည့်ပါ")
    async with httpx.AsyncClient(timeout=10) as hc:
        res = await hc.get("https://pixabay.com/api/videos/", params={"key": key, "q": query, "per_page": 6})
        if res.status_code != 200:
            raise HTTPException(status_code=res.status_code, detail="Pixabay Key မှားနေသည် သို့မဟုတ် ရှာမရပါ")
        clips = []
        for v in res.json().get("hits", []):
            vids = v.get("videos", {})
            chosen = vids.get("medium") or vids.get("small") or vids.get("tiny") or {}
            if chosen.get("url"):
                clips.append({
                    "id": v["id"],
                    "duration": v.get("duration", 10),
                    "image": chosen.get("thumbnail") or vids.get("small", {}).get("thumbnail") or "",
                    "video_url": chosen["url"],
                })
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
        raise HTTPException(status_code=400, detail="ဘာသာပြန်ရန် Gemini သို့မဟုတ် Groq Key ထည့်ပါ")

    numbered = "\n".join([f"{i+1}. {t}" for i, t in enumerate(req.titles[:16])])
    prompt = f"Translate these news headlines into clear, natural Myanmar (Burmese Unicode). Return JSON {{\"translations\": [\"...\"]}} with exact same count ({len(req.titles[:16])}):\n{numbered}"

    if g_key:
        try:
            client = genai.Client(api_key=g_key)
            res = client.models.generate_content(
                model="gemini-4-hydrogen", contents=prompt,
                config=types.GenerateContentConfig(response_mime_type="application/json"),
            )
            return json.loads(res.text)
        except Exception:
            if not q_key:
                raise HTTPException(status_code=500, detail="Gemini ဘာသာပြန် မအောင်မြင်ပါ")

    async with httpx.AsyncClient(timeout=30) as hc:
        res = await hc.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {q_key}", "Content-Type": "application/json"},
            json={"model": "openai/gpt-oss-120b", "response_format": {"type": "json_object"}, "messages": [{"role": "user", "content": prompt}]},
        )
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
        tf.write(f"{req.title}\n\n{req.hook}\n\nSource: {req.source}\n{req.url}")
    with zipfile.ZipFile(os.path.join(DOWNLOAD_DIR, zip_name), "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(mp3_path, arcname="news_voiceover.mp3")
        zf.write(txt_path, arcname="news_script.txt")
    return {"zip_url": f"/downloads/{zip_name}"}


@app.post("/api/download-link")
async def download_link(req: LinkRequest):
    if not req.url.strip():
        raise HTTPException(status_code=400, detail="URL ထည့်ပါ")
    job_id = str(uuid.uuid4())[:8]
    cookie_path = ""
    if req.cookies_text.strip():
        cookie_path = os.path.join(UPLOAD_DIR, f"{job_id}_cookies.txt")
        with open(cookie_path, "w", encoding="utf-8") as cf:
            cf.write(req.cookies_text.strip())
    try:
        meta = await asyncio.to_thread(run_ytdlp, req.url.strip(), job_id, cookie_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Download မအောင်မြင်ပါ: {str(e)}")
    finally:
        if cookie_path and os.path.exists(cookie_path):
            os.remove(cookie_path)

    video_file = next((os.path.basename(os.path.join(DOWNLOAD_DIR, f"{job_id}.{ext}")) for ext in ["mp4", "webm", "mkv", "mov"] if os.path.exists(os.path.join(DOWNLOAD_DIR, f"{job_id}.{ext}"))), None)
    if not video_file:
        raise HTTPException(status_code=500, detail="Video ဖိုင် ရှာမတွေ့ပါ")

    sub_text = ""
    subs = glob.glob(os.path.join(DOWNLOAD_DIR, f"{job_id}*.srt")) + glob.glob(os.path.join(DOWNLOAD_DIR, f"{job_id}*.vtt"))
    if subs:
        with open(subs[0], "r", encoding="utf-8", errors="ignore") as sf:
            sub_text = sf.read()[:30000]
    return {"title": meta["title"], "platform": meta["extractor"], "video_url": f"/downloads/{video_file}", "subtitle_text": sub_text}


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
        return "\n".join([f"[{int(s['start'])}s-{int(s['end'])}s] {s['text'].strip()}" for s in segs[:80]])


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
            raise HTTPException(status_code=res.status_code, detail=f"Groq Error: {res.text}")
        return json.loads(res.json()["choices"][0]["message"]["content"])


@app.post("/api/analyze-video")
async def analyze_video(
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

    job_id = str(uuid.uuid4())[:8]
    local_video = None
    temp_audio = None
    uploaded_gemini = None
    out_lang_name = TARGET_LANGS.get(target_lang, TARGET_LANGS["my"])["name"]

    try:
        if file and file.filename:
            local_video = os.path.join(UPLOAD_DIR, f"{job_id}{os.path.splitext(file.filename)[1] or '.mp4'}")
            with open(local_video, "wb") as out:
                shutil.copyfileobj(file.file, out)
        elif server_video_path:
            candidate = os.path.join(DOWNLOAD_DIR, os.path.basename(server_video_path))
            if os.path.exists(candidate):
                local_video = candidate

        audio_target = None
        if local_video and os.path.exists(local_video):
            audio_target = local_video
            if shutil.which("ffmpeg"):
                temp_audio = os.path.join(UPLOAD_DIR, f"{job_id}_listen.mp3")
                subprocess.run(["ffmpeg", "-y", "-i", local_video, "-vn", "-ac", "1", "-ar", "16000", "-b:a", "32k", temp_audio], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                if os.path.exists(temp_audio) and os.path.getsize(temp_audio) > 500:
                    audio_target = temp_audio

        whisper_text = ""
        if audio_target and q_key and os.path.getsize(audio_target) < 25 * 1024 * 1024:
            whisper_text = await groq_transcribe(audio_target, q_key)

        mode_instruction = {
            "story": f"Create a Story Recap narrated by a single 'Narrator' telling the story in engaging {out_lang_name}.",
            "dubbing": f"Translate dialogues into natural spoken {out_lang_name} labelled as Speaker 1, Speaker 2, Speaker 3.",
            "character": f"Identify distinct characters as Speaker 1, Speaker 2, Speaker 3, match each speaker's gender/age to auto_profile, and translate dialogues into natural spoken {out_lang_name}.",
        }.get(recap_mode, f"Identify speakers and translate into {out_lang_name}.")

        prompt = f"""
        Original video speech language: {source_lang}.
        Output script target languageloadRequest):
    job_id = str(uuid.uuid4())[:8]
    has_mm = bool(re.search(r"[\u1000-\u109F]", req.title + req.hook))
    voice = "my-MM-ThihaNeural" if has_mm else "en-US-GuyNeural"
    mp3_path = os.path.join(DOWNLOAD_DIR, f"{job_id}_voice.mp3")
    txt_path = os.path.join(DOWNLOAD_DIR, f"{job_id}_script.txt")
    zip_name = f"{job_id}_news_pack.zip"
    await edge_tts.Communicate(f"{req.title}. {req.hook}", voice=voice).save(mp3_path)
    with open(txt_path, "w", encoding="utf-8") as tf:
        tf.write(f"{req.title}\n\n{req.hook}\n\nSource: {req.source}\n{req.url}")
    with zipfile.ZipFile(os.path.join(DOWNLOAD_DIR, zip_name), "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(mp3_path, arcname="news_voiceover.mp3")
        zf.write(txt_path, arcname="news_script.txt")
    return {"zip_url": f"/downloads/{zip_name}"}


@app.post("/api/download-link")
async def download_link(req: LinkRequest):
    if not req.url.strip():
        raise HTTPException(status_code=400, detail="URL ထည့်ပါ")
    job_id = str(uuid.uuid4())[:8]
    try:
        meta = await asyncio.to_thread(run_ytdlp, req.url.strip(), job_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Download မအောင်မြင်ပါ: {str(e)}")

    video_file = next((os.path.basename(os.path.join(DOWNLOAD_DIR, f"{job_id}.{ext}")) for ext in ["mp4", "webm", "mkv", "mov"] if os.path.exists(os.path.join(DOWNLOAD_DIR, f"{job_id}.{ext}"))), None)
    if not video_file:
        raise HTTPException(status_code=500, detail="Video ဖိုင် ရှာမတွေ့ပါ")

    sub_text = ""
    subs = glob.glob(os.path.join(DOWNLOAD_DIR, f"{job_id}*.srt")) + glob.glob(os.path.join(DOWNLOAD_DIR, f"{job_id}*.vtt"))
    if subs:
        with open(subs[0], "r", encoding="utf-8", errors="ignore") as sf:
            sub_text = sf.read()[:30000]
    return {"title": meta["title"], "platform": meta["extractor"], "video_url": f"/downloads/{video_file}", "subtitle_text": sub_text}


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
        return "\n".join([f"[{int(s['start'])}s-{int(s['end'])}s] {s['text'].strip()}" for s in segs[:80]])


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
            raise HTTPException(status_code=res.status_code, detail=f"Groq Error: {res.text}")
        return json.loads(res.json()["choices"][0]["message"]["content"])


@app.post("/api/analyze-video")
async def analyze_video(
    gemini_api_key: str = Form(""),
    groq_api_key: str = Form(""),
    recap_mode: str = Form("character"),
    source_lang: str = Form("Auto Detect"),
    target_lang: str = Form("my"),
    model: str = Form("gemini-4-hydrogen"),
    scene_count: int = Form(6),
    server_video_path: str = Form(""),
    transcript_hint: str = Form(""),
    tmdb_context: str = Form(""),
    file: UploadFile | None = File(None),
):
    g_key = gemini_api_key.strip() or os.environ.get("GEMINI_API_KEY", "")
    q_key = groq_api_key.strip() or os.environ.get("GROQ_API_KEY", "")
    if not g_key and not q_key:
        raise HTTPException(status_code=400, detail="API Keys ထဲတွင် Gemini သို့မဟုတ် Groq Key ထည့်ပါ")

    job_id = str(uuid.uuid4())[:8]
    local_video = None
    temp_audio = None
    uploaded_gemini = None
    out_lang_name = TARGET_LANGS.get(target_lang, TARGET_LANGS["my"])["name"]

    try:
        if file and file.filename:
            local_video = os.path.join(UPLOAD_DIR, f"{job_id}{os.path.splitext(file.filename)[1] or '.mp4'}")
            with open(local_video, "wb") as out:
                shutil.copyfileobj(file.file, out)
        elif server_video_path:
            candidate = os.path.join(DOWNLOAD_DIR, os.path.basename(server_video_path))
            if os.path.exists(candidate):
                local_video = candidate

        audio_target = None
        if local_video and os.path.exists(local_video):
            audio_target = local_video
            if shutil.which("ffmpeg"):
                temp_audio = os.path.join(UPLOAD_DIR, f"{job_id}_listen.mp3")
                subprocess.run(["ffmpeg", "-y", "-i", local_video, "-vn", "-ac", "1", "-ar", "16000", "-b:a", "32k", temp_audio], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                if os.path.exists(temp_audio) and os.path.getsize(temp_audio) > 500:
                    audio_target = temp_audio

        whisper_text = ""
        if audio_target and q_key and os.path.getsize(audio_target) < 25 * 1024 * 1024:
            whisper_text = await groq_transcribe(audio_target, q_key)

        mode_instruction = {
            "story": f"Create a Story Recap narrated by a single 'Narrator' telling the story in engaging {out_lang_name}.",
            "dubbing": f"Translate dialogues into natural spoken {out_lang_name} labelled as Speaker 1, Speaker 2, Speaker 3.",
            "character": f"Identify distinct characters as Speaker 1, Speaker 2, Speaker 3, match each speaker's gender/age to auto_profile, and translate dialogues into natural spoken {out_lang_name}.",
        }.get(recap_mode, f"Identify speakers and translate into {out_lang_name}.")

        prompt = f"""
        Original video speech language: {source_lang}.
        Output script target language: {out_lang_name}.
        Task: {mode_instruction}
        Output {scene_count} chronological scenes with videoStartSec, durationSec (4-6), speaker, original_line, and natural spoken text strictly in {out_lang_name}.
        {f'TMDB Movie Info: {tmdb_context}' if tmdb_context else ''}
        {f'Whisper Audio Transcript: {whisper_text[:10000]}' if whisper_text else ''}
        {f'Additional Transcript: {transcript_hint[:8000]}' if transcript_hint else ''}
        """

        result_dict = None
        ai_provider = "Gemini"

        if g_key:
            try:
                client = genai.Client(api_key=g_key)
                contents = [prompt]
                if audio_target and not whisper_text:
                    uploaded_gemini = client.files.upload(file=audio_target)
                    while getattr(uploaded_gemini.state, "name", str(uploaded_gemini.state)) == "PROCESSING":
                        await asyncio.sleep(2)
                        uploaded_gemini = client.files.get(name=uploaded_gemini.name)
                    contents = [uploaded_gemini, prompt]
                res = client.models.generate_content(
                    model=model, contents=contents,
                    config=types.GenerateContentConfig(response_mime_type="application/json", response_schema=VideoAnalysisOutput),
                )
                result_dict = VideoAnalysisOutput.model_validate_json(res.text).model_dump()
            except Exception as ge:
                if not q_key:
                    raise HTTPException(status_code=500, detail=f"Gemini Error: {str(ge)}")

        if result_dict is None and q_key:
            ai_provider = "Groq (Backup AI)"
            result_dict = await groq_generate_json(prompt, q_key)

        saved_server_url = server_video_path
        if file and local_video and os.path.exists(local_video):
            dl_name = f"src_{job_id}{os.path.splitext(local_video)[1]}"
            shutil.copy(local_video, os.path.join(DOWNLOAD_DIR, dl_name))
            saved_server_url = f"/downloads/{dl_name}"

        result_dict["server_video_url"] = saved_server_url
        result_dict["ai_provider"] = ai_provider
        return result_dict
    finally:
        if uploaded_gemini:
            try:
                client.files.delete(name=uploaded_gemini.name)
            except Exception:
                pass
        if temp_audio and os.path.exists(temp_audio):
            os.remove(temp_audio)
        if file and local_video and os.path.exists(local_video):
            os.remove(local_video)


@app.post("/api/tts-sample")
async def tts_sample(req: TtsSampleRequest):
    voice, pitch, rate = resolve_tts(req.target_lang, req.profile)
    spoken = req.text.strip() or TARGET_LANGS.get(req.target_lang, TARGET_LANGS["my"])["sample"]
    fname = f"test_{uuid.uuid4().hex[:6]}.mp3"
    await edge_tts.Communicate(spoken[:250], voice=voice, rate=rate, pitch=pitch).save(os.path.join(DOWNLOAD_DIR, fname))
    return {"audio_url": f"/downloads/{fname}"}


@app.post("/api/render-dubbing")
async def render_dubbing(req: RenderAudioRequest):
    job_id = str(uuid.uuid4())[:8]
    seg_files = []
    has_ffmpeg = shutil.which("ffmpeg") is not None
    try:
        for idx, sc in enumerate(req.scenes):
            prof_key = req.single_voice if req.recap_mode in ("story", "dubbing") else req.speaker_voices.get(sc.speaker, "male_normal")
            voice, pitch, rate = resolve_tts(req.target_lang, prof_key)
            seg_path = os.path.join(UPLOAD_DIR, f"{job_id}_seg_{idx}.mp3")
            await edge_tts.Communicate(sc.text.strip() or " ", voice=voice, rate=rate, pitch=pitch).save(seg_path)
            seg_files.append(seg_path)

        out_mp3_name = f"{job_id}_dubbed.mp3"
        out_mp3_path = os.path.join(DOWNLOAD_DIR, out_mp3_name)
        if has_ffmpeg:
            concat_txt = os.path.join(UPLOAD_DIR, f"{job_id}_aud.txt")
            with open(concat_txt, "w") as f:
                for sf in seg_files:
                    f.write(f"file '{os.path.abspath(sf)}'\n")
            subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_txt, "-c", "copy", out_mp3_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            os.remove(concat_txt)
        else:
            with open(out_mp3_path, "wb") as out_f:
                for sf in seg_files:
                    with open(sf, "rb") as in_f:
                        out_f.write(in_f.read())
        for sf in seg_files:
            if os.path.exists(sf):
                os.remove(sf)
        return {"audio_url": f"/downloads/{out_mp3_name}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
