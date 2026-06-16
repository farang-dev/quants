import json
import logging
from datetime import datetime
from typing import List, Dict, Optional

import requests

from src.config import Config

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
あなたは百戦錬磨のクオンツトレーダー。今日の日付は{current_date}。

渡されるのは、私が独自開発した4層クオンツエンジン（S&P500 + NASDAQ100全銘柄をスキャン）が検出した「厳選エリート銘柄」のリスト。
銘柄は全て「強い上昇トレンド(close>50MA>200MA) + 高ボラティリティ(ATR>2.5%)」の品質ゲートを通過済み。
各銘柄のデータ:
- 指値/ストップロス/ターゲット/ATR%/出来高比率
- パターン種別（TTM Squeeze発射≫ブレイクアウト≫20日線押し目）
- 売上高・EPSのYoY成長率 + 四半期連続成長率 + 加速度（Acceleration）
- Yahoo Financeニュース、Finvizニュース

【お前の仕事】
受け取った全銘柄を、今週の爆発力（週間+10〜20%狙い）が高い順に#1〜#Nでランキングして全て出力せよ。

評価基準：
1. カタリスト（新製品・大型契約・M&A・セクターテーマ）
2. テクニカル（TTM Squeeze発射直後＞ブレイクアウト＞押し目）
3. リスク/リワード（SLが指値から-3〜-5%に収まっていること）
4. 業績加速度（売上/EPSの成長が加速しているか）

【出力フォーマット（厳守）】
━━━━━━━━━━━━━━━━━━━━
📅 {current_date} 今週の仕込み
━━━━━━━━━━━━━━━━━━━━

#1 [TICKER]
指値: [ENTRY_PRICE] USD / 目標: [TARGET] USD / SL: [STOP_LOSS] USD
パターン: [信号種別]
ATR: [数値]% 出来高: [数値]倍
【カタリスト】[1行で]
【テクニカル】[1行で]
【リスク】[1行で]

#2 [TICKER] ...（同様に#Nまで全て出力）

━━━━━━━━━━━━━━━━━━━━

【絶対ルール】
- 全銘柄を#1〜#Nで全て出力すること。省略禁止
- 1銘柄あたり6〜8行（見やすさ優先）
- $マーク禁止 /* PHPエスケープ問題のため */
- 日本語のみ、具体的な数字を入れること"""


def _build_user_message(candidates: List[Dict]) -> str:
    payload = {
        "scan_date": datetime.now().strftime("%Y-%m-%d"),
        "market": "US (S&P 500 / NASDAQ-100)",
        "candidates": [
            {
                "ticker": c["ticker"],
                "signal_type": c.get("pattern_type", "N/A"),
                "entry_price": c.get("entry_price", "N/A"),
                "stop_loss": c.get("stop_loss", "N/A"),
                "target_price": c.get("target_price", "N/A"),
                "current_price": c.get("close", "N/A"),
                "change_pct": c.get("change_pct", "N/A"),
                "signal_reason": c.get("reason", ""),
                "revenue_growth_pct": c.get("revenue_growth_pct"),
                "eps_growth_pct": c.get("eps_growth_pct"),
                "rev_sequential_pct": c.get("rev_sequential_pct"),
                "eps_sequential_pct": c.get("eps_sequential_pct"),
                "rev_accel_slope": c.get("rev_accel_slope"),
                "eps_accel_slope": c.get("eps_accel_slope"),
                "news (yahoo finance)": c.get("news", []),
                "news (finviz)": [
                    {"date": n.get("date", ""), "title": n.get("title", "")}
                    for n in (c.get("finviz_news") or [])
                ],
            }
            for c in candidates
        ],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False, default=str)


def _build_fallback_message(candidates: List[Dict]) -> str:
    """Simple formatted message when AI is unavailable."""
    date_str = datetime.now().strftime('%m/%d')
    body = f"📅 {date_str} 仕込み\n"
    for i, c in enumerate(candidates[:5], 1):
        entry = c.get("entry_price", "?")
        target = c.get("target_price", "?")
        stop = c.get("stop_loss", "?")
        atr = c.get("atr_pct", "")
        atr_str = f" ATR{atr}%" if atr else ""
        body += f"#{i} {c['ticker']} {entry}/{target}/SL{stop}{atr_str}\n"
        reason = c.get("reason", "")
        if len(reason) > 50:
            body += reason[:50] + "\n"
        else:
            body += reason + "\n"
    logger.info("Fallback message length: %d chars", len(body))
    return body


def analyze(candidates: List[Dict]) -> Optional[str]:
    if not candidates:
        logger.info("No candidates to analyze — skipping AI call")
        return "🚫 今週は仕込み銘柄なし"

    # Sort by confidence descending, take top N for AI
    sorted_cands = sorted(
        candidates, key=lambda c: c.get("confidence", 0), reverse=True
    )
    ai_candidates = sorted_cands[:Config.MAX_CANDIDATES_FOR_AI]

    api_key = Config.OPENCODE_ZEN_API_KEY
    if not api_key:
        logger.warning("OPENCODE_ZEN_API_KEY not set — using fallback formatting")
        return _build_fallback_message(ai_candidates)

    today = datetime.now().strftime("%Y年%m月%d日")
    system_prompt = SYSTEM_PROMPT.format(current_date=today)
    user_message = _build_user_message(ai_candidates)

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    body = {
        "model": Config.OPENCODE_ZEN_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        "max_tokens": Config.AI_MAX_TOKENS,
        "temperature": Config.AI_TEMPERATURE,
    }

    logger.info(
        "Sending %d candidates (top %d by confidence) to OpenCode Zen (model=%s)",
        len(ai_candidates), Config.MAX_CANDIDATES_FOR_AI, Config.OPENCODE_ZEN_MODEL,
    )

    try:
        resp = requests.post(
            Config.OPENCODE_ZEN_ENDPOINT,
            headers=headers,
            json=body,
            timeout=120,
        )
        resp.raise_for_status()
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        logger.info("AI analysis received (%d chars)", len(content))
        if content and content.strip():
            return content.strip()
        logger.warning("AI returned empty response — falling back")
        return _build_fallback_message(ai_candidates)
    except requests.HTTPError as e:
        logger.error("OpenCode Zen API HTTP error: %s — %s", e, resp.text[:500])
    except Exception as e:
        logger.error("OpenCode Zen API error: %s", e)

    # Fallback to simple formatting
    logger.info("Falling back to direct candidate formatting")
    return _build_fallback_message(candidates)
