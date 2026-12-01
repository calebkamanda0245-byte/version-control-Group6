import ast
import asyncio
import ipaddress
import json
import operator
import os
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from google import genai
from google.genai import types

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
TEXT_MODEL = os.getenv("TEXT_MODEL", "gemini-3.8-flash").strip()
IMAGE_MODEL = os.getenv("IMAGE_MODEL", "gemini-nano-banana-2.1").strip()

BASE_DIR = Path(__file__).parent
IMAGES_DIR = BASE_DIR / "generated_images"
IMAGES_DIR.mkdir(exist_ok=True)
DB_PATH = BASE_DIR / "kmnd_memory.db"

app = FastAPI(title="KMND AI", version="3.0.0")
client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

SYSTEM_INSTRUCTION = (
    "You are KMND AI — a fast, accurate, internet-connected AI assistant with image creation "
    "and editing capabilities. Be clear, concise, and rely strictly on verified facts from search or tools."
)

AGENT_REGEX = re.compile(
    r"\b(weather|forecast|temperature|convert|exchange rate|currency|rwf|usd|eur|kes|gbp|"
    r"bitcoin|ethereum|solana|crypto|wikipedia|calculate|compute|current time|what time)\b",
    re.IGNORECASE,
)


# -------------------- SQLITE MEMORY --------------------
def _db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db() -> None:
    with _db() as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, title TEXT NOT NULL, updated_at TEXT NOT NULL)"
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                image_url TEXT,
                sources_json TEXT NOT NULL DEFAULT '[]',
                mode TEXT NOT NULL DEFAULT 'auto',
                created_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
            )
            """
        )
        conn.commit()


init_db()


def ensure_session(session_id: str | None, title_seed: str) -> str:
    now = datetime.now(timezone.utc).isoformat()
    with _db() as conn:
        if session_id:
            row = conn.execute("SELECT id FROM sessions WHERE id = ?", (session_id,)).fetchone()
            if row:
                return session_id
        new_id = str(uuid.uuid4())
        title = title_seed.strip().replace("\n", " ")[:48] or "KMND Chat"
        conn.execute("INSERT INTO sessions (id, title, updated_at) VALUES (?, ?, ?)", (new_id, title, now))
        conn.commit()
        return new_id


def add_message(
    session_id: str,
    role: str,
    content: str,
    image_url: str | None = None,
    sources: list[dict[str, str]] | None = None,
    mode: str = "auto",
) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with _db() as conn:
        conn.execute(
            """
            INSERT INTO messages (session_id, role, content, image_url, sources_json, mode, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (session_id, role, content, image_url, json.dumps(sources or []), mode, now),
        )
        conn.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id))
        conn.commit()


def get_history(session_id: str, limit: int = 20) -> list[dict[str, Any]]:
    with _db() as conn:
        rows = conn.execute(
            "SELECT role, content, image_url, sources_json, mode FROM messages WHERE session_id = ? ORDER BY id DESC LIMIT ?",
            (session_id, limit),
        ).fetchall()
    return [
        {
            "role": r["role"],
            "content": r["content"],
            "image_url": r["image_url"],
            "sources": json.loads(r["sources_json"]),
            "mode": r["mode"],
        }
        for r in reversed(rows)
    ]


# -------------------- LIVE INTERNET TOOLS --------------------
_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_ast(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval_ast(node.left), _eval_ast(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent too large.")
        return _OPS[type(node.op)](left, right)
    raise ValueError("Unsupported expression.")


def calculate(expression: str) -> str:
    """Safely evaluate arithmetic expressions."""
    try:
        res = _eval_ast(ast.parse(expression.strip(), mode="eval"))
        return str(int(res)) if res.is_integer() else f"{res:.6g}"
    except Exception as exc:
        return f"Math error: {exc}"


def get_current_datetime() -> str:
    """Get current UTC date and time."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def get_weather(city: str) -> str:
    """Fetch live weather for any city via Open-Meteo."""
    try:
        with httpx.Client(timeout=10.0) as http:
            geo = http.get("https://geocoding-api.open-meteo.com/v1/search", params={"name": city, "count": 1}).json()
            results = geo.get("results")
            if not results:
                return f"City not found: {city}"
            p = results[0]
            wx = http.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": p["latitude"],
                    "longitude": p["longitude"],
                    "current": "temperature_2m,relative_humidity_2m,apparent_temperature,wind_speed_10m",
                    "timezone": "auto",
                },
            ).json()
            cur = wx.get("current", {})
            return (
                f"Weather in {p.get('name')}, {p.get('country', '')}: {cur.get('temperature_2m')}°C "
                f"(feels like {cur.get('apparent_temperature')}°C), Humidity {cur.get('relative_humidity_2m')}%, "
                f"Wind {cur.get('wind_speed_10m')} km/h."
            )
    except Exception as exc:
        return f"Weather lookup failed: {exc}"


def convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
    """Convert currencies using live rates (supports USD, EUR, RWF, KES, GBP, etc.)."""
    f_code, t_code = from_currency.strip().upper(), to_currency.strip().upper()
    try:
        with httpx.Client(timeout=10.0) as http:
            data = http.get(f"https://open.er-api.com/v6/latest/{f_code}").json()
            rate = data.get("rates", {}).get(t_code)
            if rate is None:
                return f"Unsupported currency pair: {f_code} -> {t_code}"
            return f"{amount} {f_code} = {round(amount * rate, 2)} {t_code} (live rate: {rate})"
    except Exception as exc:
        return f"Currency conversion failed: {exc}"


def get_crypto_price(coin: str, vs_currency: str = "usd") -> str:
    """Fetch live crypto prices from CoinGecko."""
    c_id = coin.strip().lower().replace(" ", "-")
    cur = vs_currency.strip().lower()
    try:
        with httpx.Client(timeout=10.0) as http:
            data = http.get(
                "https://api.coingecko.com/api/v3/simple/price",
                params={"ids": c_id, "vs_currencies": cur, "include_24hr_change": "true"},
            ).json()
            info = data.get(c_id)
            if not info or cur not in info:
                return f"Coin '{coin}' not found."
            chg = info.get(f"{cur}_24h_change")
            chg_txt = f" (24h: {chg:+.2f}%)" if isinstance(chg, (int, float)) else ""
            return f"{c_id.title()}: {info[cur]} {cur.upper()}{chg_txt}"
    except Exception as exc:
        return f"Crypto lookup failed: {exc}"


def search_wikipedia(topic: str) -> str:
    """Search Wikipedia for a factual summary."""
    try:
        with httpx.Client(timeout=10.0, headers={"User-Agent": "KMND-AI/3.0"}, follow_redirects=True) as http:
            hits = http.get(
                "https://en.wikipedia.org/w/api.php",
                params={"action": "query", "list": "search", "srsearch": topic, "format": "json", "srlimit": 1},
            ).json().get("query", {}).get("search", [])
            if not hits:
                return f"No Wikipedia page found for '{topic}'."
            title = hits[0]["title"].replace(" ", "_")
            data = http.get(f"https://en.wikipedia.org/api/rest_v1/page/summary/{title}").json()
            return f"{data.get('title')}: {data.get('extract', '')}"
    except Exception as exc:
        return f"Wikipedia lookup failed: {exc}"


def _is_public_url(url: str) -> bool:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    host = parsed.hostname.lower()
    if host in ("localhost", "127.0.0.1", "0.0.0.0", "::1"):
        return False
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            return False
    except ValueError:
        pass
    return True


def fetch_webpage(url: str) -> str:
    """Extract clean readable text from a public webpage URL."""
    if not _is_public_url(url):
        return "Blocked: only public http:// or https:// URLs are allowed."
    try:
        with httpx.Client(timeout=12.0, headers={"User-Agent": "KMND-AI/3.0"}, follow_redirects=True) as http:
            resp = http.get(url)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            for t in soup(["script", "style", "noscript", "header", "footer", "nav"]):
                t.decompose()
            text = " ".join(soup.get_text(separator=" ").split())
            return text[:6500] if text else "No readable text found."
    except Exception as exc:
        return f"Webpage fetch failed: {exc}"


AGENT_TOOLS = [calculate, get_current_datetime, get_weather, convert_currency, get_crypto_price, search_wikipedia, fetch_webpage]


# -------------------- GEMINI EXECUTION --------------------
def _extract_sources(response: Any) -> list[dict[str, str]]:
    sources, seen = [], set()
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return sources
    gm = getattr(candidates[0], "grounding_metadata", None)
    for chunk in getattr(gm, "grounding_chunks", None) or []:
        web = getattr(chunk, "web", None)
        uri = getattr(web, "uri", None) if web else None
        if uri and uri not in seen:
            seen.add(uri)
            sources.append({"title": getattr(web, "title", None) or uri, "url": uri})
    return sources


def _run_chat_sync(
    message: str,
    history: list[dict[str, Any]],
    mode: str,
    image_bytes: bytes | None,
    image_mime: str | None,
) -> dict[str, Any]:
    if client is None:
        raise RuntimeError("GEMINI_API_KEY is not set in .env on the server.")

    active_mode = ("agent" if AGENT_REGEX.search(message) else "web") if mode == "auto" else mode

    contents: list[types.Content] = []
    for m in history:
        contents.append(types.Content(role="model" if m["role"] == "model" else "user", parts=[types.Part.from_text(text=m["content"])]))

    user_parts: list[types.Part] = []
    if image_bytes and image_mime:
        user_parts.append(types.Part.from_bytes(data=image_bytes, mime_type=image_mime))
    user_parts.append(types.Part.from_text(text=message))
    contents.append(types.Content(role="user", parts=user_parts))

    if active_mode == "web":
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            tools=[types.Tool(google_search=types.GoogleSearch()), types.Tool(url_context=types.UrlContext())],
            temperature=0.4,
        )
    elif active_mode == "agent":
        config = types.GenerateContentConfig(system_instruction=SYSTEM_INSTRUCTION, tools=AGENT_TOOLS, temperature=0.3)
    else:
        config = types.GenerateContentConfig(system_instruction=SYSTEM_INSTRUCTION, temperature=0.7)

    try:
        resp = client.models.generate_content(model=TEXT_MODEL, contents=contents, config=config)
    except Exception:
        if active_mode == "web":
            active_mode = "chat"
            resp = client.models.generate_content(
                model=TEXT_MODEL,
                contents=contents,
                config=types.GenerateContentConfig(system_instruction=SYSTEM_INSTRUCTION, temperature=0.7),
            )
        else:
            raise

    return {
        "reply": resp.text or "No response generated.",
        "sources": _extract_sources(resp) if active_mode == "web" else [],
        "mode_used": active_mode,
    }


def _save_generated_image(data: bytes, mime_type: str) -> str:
    ext = ".jpg" if "jpeg" in mime_type else ".webp" if "webp" in mime_type else ".png"
    filename = f"{uuid.uuid4().hex}{ext}"
    (IMAGES_DIR / filename).write_bytes(data)
    return f"/images/{filename}"


def _run_image_sync(
    prompt: str,
    aspect_ratio: str,
    source_bytes: bytes | None,
    source_mime: str | None,
) -> dict[str, Any]:
    if client is None:
        raise RuntimeError("GEMINI_API_KEY is not set in .env on the server.")

    parts: list[types.Part] = []
    if source_bytes and source_mime:
        parts.append(types.Part.from_bytes(data=source_bytes, mime_type=source_mime))
    parts.append(types.Part.from_text(text=prompt))

    config = types.GenerateContentConfig(
        response_modalities=["TEXT", "IMAGE"],
        image_config=types.ImageConfig(aspect_ratio=aspect_ratio),
    )

    candidates_models = [IMAGE_MODEL, "gemini-3.1-flash-lite-image"]
    last_err: Exception | None = None
    resp = None
    for model_id in dict.fromkeys(candidates_models):
        try:
            resp = client.models.generate_content(
                model=model_id,
                contents=[types.Content(role="user", parts=parts)],
                config=config,
            )
            break
        except Exception as exc:
            last_err = exc

    if resp is None:
        raise RuntimeError(str(last_err))

    text_notes: list[str] = []
    final_img_bytes: bytes | None = None
    final_img_mime: str = "image/png"

    cand = (getattr(resp, "candidates", None) or [None])[0]
    content = getattr(cand, "content", None) if cand else None
    for part in getattr(content, "parts", None) or []:
        # Skip intermediate thought images so we return only the crisp final render
        if getattr(part, "thought", False):
            continue
        if getattr(part, "text", None):
            text_notes.append(part.text)
        inline = getattr(part, "inline_data", None)
        if inline and getattr(inline, "data", None):
            final_img_bytes = inline.data
            final_img_mime = getattr(inline, "mime_type", None) or "image/png"

    if not final_img_bytes:
        raise RuntimeError("No image was returned. Try adjusting your prompt.")

    image_url = _save_generated_image(final_img_bytes, final_img_mime)
    return {
        "reply": "\n".join(text_notes).strip() or ("Image edited." if source_bytes else "Image generated."),
        "image_url": image_url,
    }


# -------------------- ROUTES --------------------
@app.get("/", response_class=HTMLResponse)
async def serve_ui() -> HTMLResponse:
    return HTMLResponse((BASE_DIR / "static" / "index.html").read_text(encoding="utf-8"))


@app.get("/images/{filename}")
async def serve_image(filename: str) -> FileResponse:
    if not re.fullmatch(r"[a-f0-9]{32}\.(png|jpg|webp)", filename):
        raise HTTPException(status_code=400, detail="Invalid filename.")
    path = IMAGES_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Image not found.")
    return FileResponse(path)


@app.post("/api/interact")
async def interact(
    message: str = Form(default=""),
    session_id: str | None = Form(default=None),
    task: Literal["auto", "web", "agent", "chat", "generate_image", "edit_image"] = Form(default="auto"),
    aspect_ratio: Literal["1:1", "16:9", "9:16", "4:3", "3:4"] = Form(default="1:1"),
    edit_image_url: str = Form(default=""),
    image: UploadFile | None = File(default=None),
) -> dict[str, Any]:
    prompt = message.strip()
    img_bytes: bytes | None = None
    img_mime: str | None = None

    if image is not None and image.filename:
        if not image.content_type or not image.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="Only image files are supported.")
        img_bytes = await image.read()
        if len(img_bytes) > 10 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="Image must be under 10 MB.")
        img_mime = image.content_type
    elif edit_image_url.startswith("/images/"):
        fname = edit_image_url.removeprefix("/images/")
        if re.fullmatch(r"[a-f0-9]{32}\.(png|jpg|webp)", fname):
            saved_path = IMAGES_DIR / fname
            if saved_path.exists():
                img_bytes = saved_path.read_bytes()
                img_mime = "image/jpeg" if fname.endswith(".jpg") else "image/webp" if fname.endswith(".webp") else "image/png"

    if not prompt and not img_bytes:
        raise HTTPException(status_code=400, detail="Please enter a prompt or upload an image.")

    active_session = ensure_session(session_id or None, prompt or "Image Task")

    try:
        if task in ("generate_image", "edit_image"):
            if task == "edit_image" and not img_bytes:
                raise HTTPException(status_code=400, detail="Please upload an image or click 'Edit This Image' first.")
            result = await asyncio.to_thread(_run_image_sync, prompt, aspect_ratio, img_bytes, img_mime)
            user_label = f"[{'Edit' if img_bytes else 'Create'} Image • {aspect_ratio}] {prompt}"
            add_message(active_session, "user", user_label, mode=task)
            add_message(active_session, "model", result["reply"], image_url=result["image_url"], mode=task)
            return {
                "session_id": active_session,
                "reply": result["reply"],
                "image_url": result["image_url"],
                "sources": [],
                "mode_used": task,
            }

        history = get_history(active_session, limit=20)
        prompt_text = prompt or "Analyze this image in detail."
        result = await asyncio.to_thread(_run_chat_sync, prompt_text, history, task, img_bytes, img_mime)
        stored_user = f"[Image attached] {prompt_text}" if img_bytes else prompt_text
        add_message(active_session, "user", stored_user, mode=result["mode_used"])
        add_message(active_session, "model", result["reply"], sources=result["sources"], mode=result["mode_used"])
        return {
            "session_id": active_session,
            "reply": result["reply"],
            "image_url": None,
            "sources": result["sources"],
            "mode_used": result["mode_used"],
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.get("/api/sessions")
async def list_sessions() -> dict[str, list]:
    with _db() as conn:
        rows = conn.execute("SELECT id, title, updated_at FROM sessions ORDER BY updated_at DESC").fetchall()
    return {"sessions": [dict(r) for r in rows]}


@app.get("/api/sessions/{session_id}")
async def session_messages(session_id: str) -> dict[str, Any]:
    return {"session_id": session_id, "messages": get_history(session_id, limit=100)}


@app.delete("/api/sessions/{session_id}")
async def remove_session(session_id: str) -> dict[str, bool]:
    with _db() as conn:
        cur = conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        conn.commit()
    return {"deleted": cur.rowcount > 0}