import logging
import sys
from datetime import datetime

from src.config import Config
from src.scanner import scan, check_market_condition
from src.ai_analyzer import analyze
from src.notifier import send_whatsapp
from src.telegram_notifier import send_telegram

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("main")


def main() -> int:
    logger.info("=" * 60)
    logger.info("QUANTS MORNING SCAN — %s", datetime.now().strftime("%Y-%m-%d %H:%M"))
    logger.info("=" * 60)

    # Layer 1: Market-wide condition filter
    logger.info("Layer 1/4: Checking market condition (QQQ/SPY MAs)...")
    bullish, market_msg = check_market_condition()
    if not bullish:
        logger.warning("Market condition bearish — aborting scan")
        logger.info(market_msg)
        send_telegram(market_msg)
        send_whatsapp(market_msg)
        return 0

    # Layer 2+3: Scan for patterns with technical + fundamental filters
    logger.info("Layer 2-3/4: Scanning universe (TTM Squeeze + Acceleration)...")
    candidates = scan()

    if not candidates:
        logger.info("No candidates passed screening — nothing to analyze")
        no_trade = "🚫 今週は仕込み銘柄なし"
        logger.info(no_trade)
        send_whatsapp(no_trade)
        return 0

    logger.info(
        "Candidates for Layer 4 AI analysis: %s",
        [f"{c['ticker']}(accel: rev{c.get('rev_accel_slope','?')}/eps{c.get('eps_accel_slope','?')})" for c in candidates],
    )

    # Layer 4: OpenCode Zen AI analysis
    logger.info("Layer 4/4: Running AI cross-analysis (catalyst + anomaly)...")
    verdict = analyze(candidates)

    logger.info("AI verdict:\n%s", verdict)

    # Notify via WhatsApp
    # Send to Telegram (primary — reliable, no character limits)
    logger.info("Dispatching Telegram notification...")
    tg_ok = send_telegram(verdict)
    if tg_ok:
        logger.info("Telegram delivered (%d chars)", len(verdict))
    else:
        logger.warning("Telegram failed — check TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID")

    # Also send to WhatsApp as fallback
    logger.info("Dispatching WhatsApp notification...")
    wa_ok = send_whatsapp(verdict)
    if wa_ok:
        logger.info("WhatsApp delivered")
    else:
        logger.warning("WhatsApp skipped or failed (check CallMeBot config)")

    if not tg_ok and not wa_ok:
        logger.error("All notification channels failed!")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
