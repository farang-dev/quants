import os


class Config:
    # OpenCode Zen (OpenAI-compatible chat completions API)
    OPENCODE_ZEN_API_KEY = os.environ.get("OPENCODE_ZEN_API_KEY", "")
    OPENCODE_ZEN_ENDPOINT = "https://opencode.ai/zen/v1/chat/completions"
    OPENCODE_ZEN_MODEL = os.environ.get("OPENCODE_ZEN_MODEL", "big-pickle")

    # CallMeBot WhatsApp (https://www.callmebot.com/blog/free-api-whatsapp-messages/)
    CALLMEBOT_PHONE = os.environ.get("CALLMEBOT_PHONE", "")
    CALLMEBOT_API_KEY = os.environ.get("CALLMEBOT_API_KEY", "")

    # Telegram Bot (primary notification channel — no char limit, free, reliable)
    TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
    TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")

    # Layer 1 — Market-wide filter
    MARKET_MA_MIN_CLOSE_ABOVE_PCT = float(os.environ.get("MARKET_MA_MIN_CLOSE_ABOVE_PCT", "0.0"))

    # Layer 2 — TTM Squeeze
    SQUEEZE_MIN_VOLUME_RATIO = float(os.environ.get("SQUEEZE_MIN_VOLUME_RATIO", "3.0"))
    SQUEEZE_BB_LENGTH = int(os.environ.get("SQUEEZE_BB_LENGTH", "20"))
    SQUEEZE_BB_STD = float(os.environ.get("SQUEEZE_BB_STD", "2.0"))
    SQUEEZE_KC_LENGTH = int(os.environ.get("SQUEEZE_KC_LENGTH", "20"))
    SQUEEZE_KC_MULTIPLIER = float(os.environ.get("SQUEEZE_KC_MULTIPLIER", "1.5"))

    # Layer 2 — Quality gates (momentum + volatility)
    MIN_ATR_PCT = float(os.environ.get("MIN_ATR_PCT", "2.5"))
    MIN_RSI = float(os.environ.get("MIN_RSI", "45"))
    MIN_VOLUME_RATIO = float(os.environ.get("MIN_VOLUME_RATIO", "1.2"))

    # Layer 2 — Conventional patterns
    VOLUME_SPIKE_THRESHOLD = float(os.environ.get("VOLUME_SPIKE_THRESHOLD", "3.0"))
    RESISTANCE_LOOKBACK_DAYS = int(os.environ.get("RESISTANCE_LOOKBACK_DAYS", "63"))
    BREAKOUT_THRESHOLD_PCT = float(os.environ.get("BREAKOUT_THRESHOLD_PCT", "1.0"))
    MIN_REVENUE_GROWTH_PCT = float(os.environ.get("MIN_REVENUE_GROWTH_PCT", "25.0"))
    MIN_EPS_GROWTH_PCT = float(os.environ.get("MIN_EPS_GROWTH_PCT", "25.0"))

    # Layer 3 — Acceleration scoring
    MIN_ACCELERATION_SCORE = float(os.environ.get("MIN_ACCELERATION_SCORE", "0.0"))

    # Screening batching
    BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "100"))
    MAX_WORKERS = int(os.environ.get("MAX_WORKERS", "20"))

    # AI analysis
    AI_MAX_TOKENS = int(os.environ.get("AI_MAX_TOKENS", "8192"))
    AI_TEMPERATURE = float(os.environ.get("AI_TEMPERATURE", "0.3"))
    MAX_CANDIDATES_FOR_AI = int(os.environ.get("MAX_CANDIDATES_FOR_AI", "5"))
