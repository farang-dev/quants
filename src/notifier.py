import logging
from typing import List

import requests

from src.config import Config

logger = logging.getLogger(__name__)

CALLMEBOT_URL = "https://api.callmebot.com/whatsapp.php"


CALLMEBOT_MAX_CHARS = 600


def _sanitize(text: str) -> str:
    """CallMeBot (PHP) interprets $X as a variable — escape/replace."""
    text = text.replace("$", "USD ")
    return text.strip()


def _send_chunk(phone: str, apikey: str, text: str) -> bool:
    params = {"phone": phone, "text": text, "apikey": apikey}
    try:
        resp = requests.get(CALLMEBOT_URL, params=params, timeout=30)
        logger.info("CallMeBot: HTTP %s — %s", resp.status_code, resp.text.strip()[:150])
        resp.raise_for_status()
        return True
    except Exception as e:
        logger.error("CallMeBot send failed: %s", e)
        return False


def send_whatsapp(message_body: str) -> bool:
    phone = Config.CALLMEBOT_PHONE
    apikey = Config.CALLMEBOT_API_KEY

    if not phone or not apikey:
        logger.warning("CallMeBot credentials not configured — skipping WhatsApp send")
        return False

    body = _sanitize(message_body)

    # Split into ≤600-char chunks
    if len(body) <= CALLMEBOT_MAX_CHARS:
        return _send_chunk(phone, apikey, body)

    lines = body.split("\n")
    chunks: List[str] = []
    current = ""
    for line in lines:
        candidate = current + ("\n" if current else "") + line
        if len(candidate) > CALLMEBOT_MAX_CHARS:
            if current:
                chunks.append(current)
            current = line
        else:
            current = candidate
    if current:
        chunks.append(current)

    logger.warning("Splitting %d chars into %d messages", len(body), len(chunks))
    success = True
    for i, chunk in enumerate(chunks):
        logger.info("Sending chunk %d/%d (%d chars)", i + 1, len(chunks), len(chunk))
        if not _send_chunk(phone, apikey, chunk):
            success = False
    return success
