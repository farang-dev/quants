import io
import logging
import math
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import pandas_ta as ta
import requests
import yfinance as yf
from lxml import html

from src.config import Config

logger = logging.getLogger(__name__)

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/126.0.0.0 Safari/537.36"
    )
}

# ---- Ticker lists ----------------------------------------------------------

def _get_wikipedia_table(url: str, contains_col: str) -> List[str]:
    resp = requests.get(url, headers=_HEADERS, timeout=30)
    resp.raise_for_status()
    tables = pd.read_html(io.StringIO(resp.text))
    for t in tables:
        if contains_col in t.columns:
            raw = t[contains_col].astype(str).str.replace(r"\.", "-", regex=True).tolist()
            return [t for t in raw if t != "nan"]
    return []


def get_sp500_tickers() -> List[str]:
    try:
        return _get_wikipedia_table(
            "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", "Symbol"
        )
    except Exception as e:
        logger.warning("Failed to fetch S&P 500 tickers: %s", e)
        return []


def get_nasdaq100_tickers() -> List[str]:
    try:
        return _get_wikipedia_table(
            "https://en.wikipedia.org/wiki/Nasdaq-100", "Ticker"
        )
    except Exception as e:
        logger.warning("Failed to fetch NASDAQ-100 tickers: %s", e)
        return []


# ---- Layer 1: Market-wide filter ------------------------------------------

def check_market_condition() -> Tuple[bool, str]:
    """
    Check QQQ and SPY 21-day EMA and 50-day SMA.
    Returns (is_bullish, message).
    If either ETF closes below its 21EMA or 50SMA → bearish → abort stock picking.
    """
    try:
        etfs = yf.download(
            ["QQQ", "SPY"], period="6mo", group_by="ticker",
            auto_adjust=False, progress=False, threads=True,
        )
    except Exception as e:
        logger.warning("Market check yfinance download failed: %s", e)
        return True, ""  # fail open so scan still runs

    issues: List[str] = []
    for ticker in ["QQQ", "SPY"]:
        try:
            if isinstance(etfs.columns, pd.MultiIndex):
                if ticker not in etfs.columns.levels[0]:
                    issues.append(f"{ticker} data unavailable")
                    continue
                tdf = etfs[ticker].dropna()
            else:
                tdf = etfs.dropna()
            close = tdf["Close"].astype(float)
            if len(close) < 50:
                continue
            ema21 = ta.ema(close, length=21).iloc[-1]
            sma50 = ta.sma(close, length=50).iloc[-1]
            last_close = float(close.iloc[-1])
            if pd.isna(ema21) or pd.isna(sma50):
                continue
            min_above = Config.MARKET_MA_MIN_CLOSE_ABOVE_PCT
            above_ema = (last_close / ema21 - 1) * 100
            above_sma = (last_close / sma50 - 1) * 100
            if above_ema < min_above:
                issues.append(
                    f"{ticker} 終値${last_close:.0f} < 21EMA${ema21:.0f} "
                    f"({above_ema:+.1f}%)"
                )
            if above_sma < min_above:
                issues.append(
                    f"{ticker} 終値${last_close:.0f} < 50SMA${sma50:.0f} "
                    f"({above_sma:+.1f}%)"
                )
        except Exception as e:
            logger.warning("Market check error for %s: %s", ticker, e)
            continue

    if issues:
        msg = (
            "⚠️ 市場環境悪化のため、現在はノーポジ（現金100%）を徹底せよ\n"
            + "\n".join(issues)
        )
        logger.warning("Market condition BEARISH:\n%s", msg)
        return False, msg

    logger.info("Market condition BULLISH — all checks passed")
    return True, ""


# ---- Layer 2: Pattern detection -------------------------------------------

def _detect_patterns(df: pd.DataFrame) -> List[Dict]:
    """
    Run entry-pattern detectors with strict quality gates.

    KPI: +10~20%/week, SL -3~-5%, 3-7 day hold.
    Only stocks in STRONG UPTREND with HIGH VOLATILITY pass.
    """
    if df is None or len(df) < 60:
        return []

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)

    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    volume = df["Volume"].astype(float)

    # Indicators
    sma20 = ta.sma(close, length=20)
    sma50 = ta.sma(close, length=50)
    sma200 = ta.sma(close, length=200) if len(df) >= 200 else None
    rsi = ta.rsi(close, length=14)
    atr = ta.atr(high, low, close, length=14)

    l_close = float(close.iloc[-1])
    l_high = float(high.iloc[-1])
    l_low = float(low.iloc[-1])
    l_volume = float(volume.iloc[-1])
    l_sma20 = float(sma20.iloc[-1]) if sma20 is not None and not pd.isna(sma20.iloc[-1]) else None
    l_sma50 = float(sma50.iloc[-1]) if sma50 is not None and not pd.isna(sma50.iloc[-1]) else None
    l_sma200 = float(sma200.iloc[-1]) if sma200 is not None and not pd.isna(sma200.iloc[-1]) else None
    l_rsi = float(rsi.iloc[-1]) if rsi is not None and not pd.isna(rsi.iloc[-1]) else None
    l_atr = float(atr.iloc[-1]) if atr is not None and not pd.isna(atr.iloc[-1]) else None

    avg_vol_20 = float(volume.rolling(20).mean().iloc[-1])
    vol_ratio = l_volume / avg_vol_20 if avg_vol_20 > 0 else 0.0

    # === QUALITY GATES (must pass ALL) ===
    # Gate 1: Uptrend — close > sma50 > sma200 (golden cross)
    if l_sma50 is None:
        return []
    if l_close <= l_sma50:
        return []
    if l_sma200 is not None and l_sma50 <= l_sma200:
        return []

    # Gate 2: SMA50 slope > 0 (rising trend)
    if len(close) >= 60:
        sma50_slope = (sma50.iloc[-1] / sma50.iloc[-10] - 1) * 100
        if sma50_slope <= 0:
            return []

    # Gate 3: RSI > min (not oversold/weak)
    if l_rsi is not None and l_rsi < Config.MIN_RSI:
        return []

    # Gate 4: ATR% >= min (enough daily volatility for 10-20% weekly)
    atr_pct = (l_atr / l_close * 100) if l_atr and l_close > 0 else 0
    if atr_pct < Config.MIN_ATR_PCT:
        return []

    # Gate 5: Volume ratio >= min
    if vol_ratio < Config.MIN_VOLUME_RATIO:
        return []

    # === PATTERNS (high momentum only) ===

    def _fmt_entry(entry: float) -> float:
        return round(entry, 2)

    patterns: List[Dict] = []

    # --- TTM SQUEEZE BREAKOUT (highest priority) ---
    bb = ta.bbands(close, length=Config.SQUEEZE_BB_LENGTH, std=Config.SQUEEZE_BB_STD)
    kc = ta.kc(high, low, close, length=Config.SQUEEZE_KC_LENGTH, scalar=Config.SQUEEZE_KC_MULTIPLIER)
    squeeze_triggered = False
    if bb is not None and kc is not None and not bb.isna().iloc[-1].any() and not kc.isna().iloc[-1].any():
        bb_width = bb.iloc[-1]["BBU_20_2.0_2.0"] - bb.iloc[-1]["BBL_20_2.0_2.0"]
        kc_width = kc.iloc[-1]["KCUe_20_1.5"] - kc.iloc[-1]["KCLe_20_1.5"]
        squeeze_on = bb_width < kc_width
        if squeeze_on:
            prev_bb_width = bb.iloc[-2]["BBU_20_2.0_2.0"] - bb.iloc[-2]["BBL_20_2.0_2.0"]
            prev_kc_width = kc.iloc[-2]["KCUe_20_1.5"] - kc.iloc[-2]["KCLe_20_1.5"]
            squeeze_just_fired = prev_bb_width >= prev_kc_width
            lb = min(len(df) - 10, 63)
            resistance = float(high.iloc[:lb].max()) if lb >= 20 else None
            if resistance and l_close > resistance and vol_ratio >= Config.SQUEEZE_MIN_VOLUME_RATIO:
                squeeze_triggered = True
                entry = _fmt_entry(l_close)
                stop = round(l_close * 0.95, 2)
                target = round(l_close * 1.20, 2)
                conf = round(min(vol_ratio / 4, 1.0) * (1.1 if squeeze_just_fired else 1.0), 2)
                patterns.append({
                    "type": "ttm_squeeze_breakout",
                    "entry": entry, "stop_loss": stop, "target": target,
                    "confidence": conf, "atr_pct": round(atr_pct, 1), "vol_ratio": round(vol_ratio, 1),
                    "reason": (
                        f"🔥 TTM Squeeze発射！3ヶ月高値を出来高{vol_ratio:.1f}倍で突破、"
                        f"ATR{atr_pct:.1f}%の高ボラ"
                    ),
                })

    # --- BREAKOUT above resistance + volume spike ---
    if not squeeze_triggered:
        lb = min(len(df) - 10, 63)
        if lb >= 20:
            resistance = float(high.iloc[:lb].max())
            if resistance > 0 and l_close > resistance * 1.005:
                entry = _fmt_entry(l_close)
                stop = round(resistance * 0.97, 2)
                target = round(l_close * 1.20, 2)
                vol_score = min(vol_ratio / 3, 1.0)
                patterns.append({
                    "type": "breakout",
                    "entry": entry, "stop_loss": stop, "target": target,
                    "confidence": round(vol_score * 0.9, 2),
                    "atr_pct": round(atr_pct, 1), "vol_ratio": round(vol_ratio, 1),
                    "reason": (
                        f"🚀 ブレイクアウト！3ヶ月高値を突破、出来高{vol_ratio:.1f}倍"
                    ),
                })

    # --- PULLBACK to rising 20MA (momentum dip buy) ---
    if l_sma20 and l_sma20 > 0 and not squeeze_triggered:
        dist_ma20 = (l_close / l_sma20 - 1) * 100
        if len(close) >= 25:
            sma20_slope = (sma20.iloc[-1] / sma20.iloc[-5] - 1) * 100
            if -2 <= dist_ma20 <= 0.5 and sma20_slope > 0:
                entry = _fmt_entry(l_sma20)
                stop = round(l_sma20 * 0.95, 2)
                target = round(l_close * 1.15, 2)
                patterns.append({
                    "type": "pullback_ma20",
                    "entry": entry, "stop_loss": stop, "target": target,
                    "confidence": 0.65, "atr_pct": round(atr_pct, 1), "vol_ratio": round(vol_ratio, 1),
                    "reason": (
                        f"📈 20日線押し目！上昇トレンド中の20日線タッチ、"
                        f"ATR{atr_pct:.1f}%のリバウンド狙い"
                    ),
                })

    return patterns


# ---- Layer 3: Fundamentals + Acceleration Scoring --------------------------

def _get_fundamentals_legacy(ticker: str) -> Optional[Dict]:
    """Simple YoY growth (fallback when acceleration data is insufficient)."""
    try:
        stock = yf.Ticker(ticker)
        fs = stock.quarterly_financials
        if fs is None or fs.empty:
            return None
        cols = fs.columns
        if len(cols) < 4:
            return None
        rev = eps = None
        if "Total Revenue" in fs.index:
            latest = fs.loc["Total Revenue", cols[0]]
            year_ago = fs.loc["Total Revenue", cols[4]] if len(cols) > 4 else None
            if latest is not None and year_ago is not None and year_ago != 0:
                rev = float((latest / year_ago - 1) * 100)
        if "Diluted EPS" in fs.index:
            latest = fs.loc["Diluted EPS", cols[0]]
            year_ago = fs.loc["Diluted EPS", cols[4]] if len(cols) > 4 else None
            if latest is not None and year_ago is not None and year_ago != 0:
                eps = float((latest / year_ago - 1) * 100)
        return {"ticker": ticker, "revenue_growth_pct": rev, "eps_growth_pct": eps}
    except Exception:
        return None


def _get_acceleration_score(ticker: str) -> Optional[Dict]:
    """
    Calculate revenue/EPS *acceleration* over the last 3 quarters.
    Returns growth rates and the slope (positive = accelerating growth).
    """
    try:
        stock = yf.Ticker(ticker)
        fs = stock.quarterly_financials
        if fs is None or fs.empty or len(fs.columns) < 4:
            return None
        cols = fs.columns

        rev_rates: List[Optional[float]] = []
        if "Total Revenue" in fs.index:
            for i in range(min(3, len(cols) - 1)):
                curr = fs.loc["Total Revenue", cols[i]]
                prev = fs.loc["Total Revenue", cols[i + 1]]
                if curr is not None and prev is not None and prev != 0:
                    rev_rates.append(float((curr / prev - 1) * 100))
                else:
                    rev_rates.append(None)
            rev_rates = rev_rates[:3]

        eps_rates: List[Optional[float]] = []
        if "Diluted EPS" in fs.index:
            for i in range(min(3, len(cols) - 1)):
                curr = fs.loc["Diluted EPS", cols[i]]
                prev = fs.loc["Diluted EPS", cols[i + 1]]
                if curr is not None and prev is not None and prev != 0:
                    eps_rates.append(float((curr / prev - 1) * 100))
                else:
                    eps_rates.append(None)
            eps_rates = eps_rates[:3]

        # Slope of sequential growth rates (polyfit degree 1)
        rev_accel = None
        valid_rev = [x for x in rev_rates if x is not None]
        if len(valid_rev) >= 3:
            y = np.array(valid_rev)
            x = np.arange(len(y))
            rev_accel = float(np.polyfit(x, y, 1)[0])

        eps_accel = None
        valid_eps = [x for x in eps_rates if x is not None]
        if len(valid_eps) >= 3:
            y = np.array(valid_eps)
            x = np.arange(len(y))
            eps_accel = float(np.polyfit(x, y, 1)[0])

        # Also compute YoY for backward compat
        rev_yoy = None
        if len(cols) > 4 and "Total Revenue" in fs.index:
            c0 = fs.loc["Total Revenue", cols[0]]
            c4 = fs.loc["Total Revenue", cols[4]]
            if c0 is not None and c4 is not None and c4 != 0:
                rev_yoy = float((c0 / c4 - 1) * 100)
        eps_yoy = None
        if len(cols) > 4 and "Diluted EPS" in fs.index:
            c0 = fs.loc["Diluted EPS", cols[0]]
            c4 = fs.loc["Diluted EPS", cols[4]]
            if c0 is not None and c4 is not None and c4 != 0:
                eps_yoy = float((c0 / c4 - 1) * 100)

        return {
            "ticker": ticker,
            "rev_sequential_pct": [round(x, 2) if x is not None else None for x in rev_rates],
            "eps_sequential_pct": [round(x, 2) if x is not None else None for x in eps_rates],
            "rev_accel_slope": round(rev_accel, 2) if rev_accel is not None else None,
            "eps_accel_slope": round(eps_accel, 2) if eps_accel is not None else None,
            "revenue_growth_pct": round(rev_yoy, 2) if rev_yoy is not None else None,
            "eps_growth_pct": round(eps_yoy, 2) if eps_yoy is not None else None,
        }
    except Exception:
        return None


# ---- News (Finviz + yfinance) ----------------------------------------------

def _get_finviz_news(ticker: str, max_items: int = 8) -> List[Dict]:
    try:
        url = f"https://finviz.com/quote.ashx?t={ticker.lower()}"
        resp = requests.get(url, headers=_HEADERS, timeout=15)
        resp.raise_for_status()
        tree = html.fromstring(resp.content)
        rows = tree.xpath("//table[@id='news-table']//tr")
        news: List[Dict] = []
        for row in rows:
            tds = row.xpath("./td")
            if len(tds) >= 2:
                date_text = tds[0].text_content().strip()
                links = tds[1].xpath(".//a")
                if links:
                    title = links[0].text_content().strip()
                    href = links[0].get("href", "")
                    news.append({"date": date_text, "title": title, "url": href})
        return news[:max_items]
    except Exception:
        return []


def _get_news_headlines(ticker: str, max_items: int = 5) -> List[str]:
    try:
        stock = yf.Ticker(ticker)
        news = getattr(stock, "news", []) or []
        return [item.get("title", "") for item in news[:max_items] if item.get("title")]
    except Exception:
        return []


# ---- Batch pipeline --------------------------------------------------------

def _analyze_batch(tickers: List[str]) -> List[Dict]:
    """
    Download price data for a batch and run pattern detection.
    Returns entries for every ticker that triggers *at least one* pattern.
    """
    if not tickers:
        return []

    try:
        data = yf.download(
            tickers, period="6mo", group_by="ticker",
            auto_adjust=False, progress=False, threads=True,
        )
    except Exception as e:
        logger.warning("Batch download failed for %d tickers: %s", len(tickers), e)
        return []

    results: List[Dict] = []
    for t in tickers:
        try:
            if isinstance(data.columns, pd.MultiIndex):
                if t not in data.columns.levels[0]:
                    continue
                tdf = data[t].dropna()
            else:
                tdf = data.dropna()
        except Exception:
            continue

        patterns = _detect_patterns(tdf)
        if patterns:
            results.append({"ticker": t, "patterns": patterns})
    return results


# ---- Public entry point ----------------------------------------------------

def scan() -> List[Dict]:
    logger.info("Fetching ticker universe...")
    sp500 = get_sp500_tickers()
    ndx100 = get_nasdaq100_tickers()
    universe = list(dict.fromkeys(sp500 + ndx100))
    logger.info("Universe size: %d unique tickers", len(universe))
    if not universe:
        logger.error("No tickers loaded — aborting scan")
        return []

    # Stage 1: Pattern detection (all 500+ tickers, batched & parallel)
    raw_hits: List[Dict] = []
    batch_size = Config.BATCH_SIZE
    with ThreadPoolExecutor(max_workers=Config.MAX_WORKERS) as pool:
        fut_map = {}
        for i in range(0, len(universe), batch_size):
            batch = universe[i: i + batch_size]
            fut = pool.submit(_analyze_batch, batch)
            fut_map[fut] = batch
        for fut in as_completed(fut_map):
            raw_hits.extend(fut.result())

    logger.info("Tickers with buyable patterns: %d", len(raw_hits))
    if not raw_hits:
        return []

    # Stage 2: Acceleration scoring (Layer 3) for pattern hits
    pattern_tickers = [r["ticker"] for r in raw_hits]
    accel_map: Dict[str, Dict] = {}
    with ThreadPoolExecutor(max_workers=Config.MAX_WORKERS) as pool:
        fut_map = {pool.submit(_get_acceleration_score, t): t for t in pattern_tickers}
        for fut in as_completed(fut_map):
            res = fut.result()
            if res:
                accel_map[res["ticker"]] = res

    # Stage 3: Merge & filter by fundamentals + acceleration
    candidates: List[Dict] = []
    for r in raw_hits:
        t = r["ticker"]
        a = accel_map.get(t, {})
        rev = a.get("revenue_growth_pct")
        eps = a.get("eps_growth_pct")
        rev_accel = a.get("rev_accel_slope")
        eps_accel = a.get("eps_accel_slope")

        # Fundamental filter: if we have data, require >10% YoY growth
        if rev is not None and rev < 10 and eps is not None and eps < 10:
            continue
        # Acceleration filter: positive slope preferred
        if rev_accel is not None and eps_accel is not None:
            if rev_accel < Config.MIN_ACCELERATION_SCORE and eps_accel < Config.MIN_ACCELERATION_SCORE:
                continue

        # Pick the single best pattern for this ticker (highest confidence)
        best = max(r["patterns"], key=lambda p: p["confidence"])

        candidates.append({
            "ticker": t,
            "pattern_type": best["type"],
            "entry_price": best["entry"],
            "stop_loss": best["stop_loss"],
            "target_price": best["target"],
            "reason": best["reason"],
            "confidence": best["confidence"],
            "atr_pct": best.get("atr_pct"),
            "vol_ratio": best.get("vol_ratio"),
            "revenue_growth_pct": rev,
            "eps_growth_pct": eps,
            "rev_sequential_pct": a.get("rev_sequential_pct"),
            "eps_sequential_pct": a.get("eps_sequential_pct"),
            "rev_accel_slope": rev_accel,
            "eps_accel_slope": eps_accel,
        })

    logger.info("Candidates after fundamental + acceleration filter: %d", len(candidates))
    if not candidates:
        return []

    # Stage 4: Sort by composite score and keep top N for AI (Layer 4)
    PATTERN_RANK = {"ttm_squeeze_breakout": 30, "breakout": 20, "pullback_ma20": 10}

    def _composite_score(c: Dict) -> float:
        score = PATTERN_RANK.get(c.get("pattern_type", ""), 0)
        score += c.get("confidence", 0) * 10
        atr = c.get("atr_pct", 0)
        if atr:
            score += min(atr, 10)
        rev = c.get("rev_accel_slope")
        eps = c.get("eps_accel_slope")
        if rev is not None:
            score += min(max(rev, -10), 10)
        if eps is not None:
            score += min(max(eps, -10), 10)
        return score

    candidates.sort(key=_composite_score, reverse=True)
    top_n = Config.MAX_CANDIDATES_FOR_AI
    if len(candidates) > top_n:
        logger.info("Trimming to top %d candidates by composite score", top_n)
        candidates = candidates[:top_n]

    # Stage 5: Enrich with latest prices, yfinance news & Finviz news
    tickers = [c["ticker"] for c in candidates]
    try:
        prices = yf.download(
            tickers, period="5d", group_by="ticker",
            auto_adjust=False, progress=False, threads=True,
        )
        for c in candidates:
            t = c["ticker"]
            try:
                if isinstance(prices.columns, pd.MultiIndex) and t in prices.columns.levels[0]:
                    pdf = prices[t].dropna()
                else:
                    pdf = prices.dropna()
                if not pdf.empty:
                    c["close"] = round(float(pdf["Close"].iloc[-1]), 2)
                    c["volume"] = int(pdf["Volume"].iloc[-1])
                    prev_close = float(pdf["Close"].iloc[-2]) if len(pdf) > 1 else c["close"]
                    c["change_pct"] = round((c["close"] / prev_close - 1) * 100, 2)
            except Exception:
                c["close"] = c.get("close", 0)
                c["volume"] = c.get("volume", 0)
                c["change_pct"] = c.get("change_pct", 0.0)
    except Exception as e:
        logger.warning("Failed to enrich prices: %s", e)

    with ThreadPoolExecutor(max_workers=Config.MAX_WORKERS) as pool:
        fut_map = {pool.submit(_get_news_headlines, c["ticker"]): c for c in candidates}
        for fut in as_completed(fut_map):
            cand = fut_map[fut]
            try:
                cand["news"] = fut.result()
            except Exception:
                cand["news"] = []

    with ThreadPoolExecutor(max_workers=Config.MAX_WORKERS) as pool:
        fut_map = {pool.submit(_get_finviz_news, c["ticker"]): c for c in candidates}
        for fut in as_completed(fut_map):
            cand = fut_map[fut]
            try:
                cand["finviz_news"] = fut.result()
            except Exception:
                cand["finviz_news"] = []

    return candidates
