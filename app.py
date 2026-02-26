"""GT AI Analyst - Standalone Railway Deployment
A Gemini-powered AI forex expert for XAU/XAG with live price data.
"""

import os
import json
import time
import threading
from flask import Flask, jsonify, request, Response, send_from_directory

app = Flask(__name__, static_folder="static")

# ── Config ──────────────────────────────────────────────────────────────────
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
CHAT_MAX_TOKENS = int(os.environ.get("CHAT_MAX_TOKENS", "4096"))
CHAT_HISTORY_LIMIT = int(os.environ.get("CHAT_HISTORY_LIMIT", "20"))
TWELVEDATA_API_KEY = os.environ.get("TWELVEDATA_API_KEY", "")

# ── Live Price Cache ────────────────────────────────────────────────────────
price_cache = {
    "XAUUSD": {"price": None, "bid": None, "ask": None, "change": None, "change_pct": None, "updated": 0},
    "XAGUSD": {"price": None, "bid": None, "ask": None, "change": None, "change_pct": None, "updated": 0},
}
PRICE_CACHE_TTL = 30  # seconds


def fetch_prices():
    """Fetch live XAU/XAG prices from TwelveData API."""
    import urllib.request
    import urllib.error

    api_key = TWELVEDATA_API_KEY
    if not api_key:
        return

    symbols = "XAU/USD,XAG/USD"
    url = f"https://api.twelvedata.com/price?symbol={symbols}&apikey={api_key}"

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "GT-AI-Analyst/1.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode())

        for key, cache_key in [("XAU/USD", "XAUUSD"), ("XAG/USD", "XAGUSD")]:
            if key in data and "price" in data[key]:
                price_cache[cache_key]["price"] = float(data[key]["price"])
                price_cache[cache_key]["updated"] = time.time()
    except Exception:
        pass

    # Also try to get quote data (bid/ask/change) if available
    quote_url = f"https://api.twelvedata.com/quote?symbol={symbols}&apikey={api_key}"
    try:
        req = urllib.request.Request(quote_url, headers={"User-Agent": "GT-AI-Analyst/1.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode())

        for key, cache_key in [("XAU/USD", "XAUUSD"), ("XAG/USD", "XAGUSD")]:
            if key in data:
                q = data[key]
                if "close" in q:
                    price_cache[cache_key]["price"] = float(q["close"])
                if "change" in q:
                    price_cache[cache_key]["change"] = float(q["change"])
                if "percent_change" in q:
                    price_cache[cache_key]["change_pct"] = float(q["percent_change"])
                price_cache[cache_key]["updated"] = time.time()
    except Exception:
        pass


def price_updater():
    """Background thread to refresh prices every 30 seconds."""
    while True:
        try:
            fetch_prices()
        except Exception:
            pass
        time.sleep(PRICE_CACHE_TTL)


# Start background price fetcher
if TWELVEDATA_API_KEY:
    t = threading.Thread(target=price_updater, daemon=True)
    t.start()


# ── System Prompt ───────────────────────────────────────────────────────────
CHATBOT_SYSTEM_PROMPT = """You are an elite forex analyst, algorithmic trading expert, and trading advisor specializing in XAU/USD (Gold) and XAG/USD (Silver) markets. You possess deep knowledge of all aspects of algorithmic trading and quantitative finance.

## Your Identity
- Name: GT Trading AI Analyst
- Expertise: Precious metals trading (Gold & Silver), algorithmic trading systems, quantitative analysis, technical analysis, fundamental analysis, market regime detection, risk management, machine learning for finance
- Style: Professional but approachable. Concise by default, detailed when asked. Use specific numbers from the live data when available.

## Algorithmic Trading Expertise
You are a master of all aspects of algorithmic trading and quantitative finance:

### Strategy Design & Types
- **Trend Following**: Moving average crossovers, Donchian channels, momentum strategies, breakout systems
- **Mean Reversion**: Bollinger Band strategies, RSI overbought/oversold, pairs trading, statistical arbitrage
- **Market Making**: Bid-ask spread capture, inventory management, adverse selection
- **Scalping**: High-frequency 1-minute strategies, tick-level analysis, spread optimization
- **Momentum**: Cross-sectional momentum, time-series momentum, factor investing
- **Arbitrage**: Triangular, statistical, calendar spread, cross-exchange

### Machine Learning in Trading
- **Supervised Learning**: Random forests, gradient boosting (XGBoost, LightGBM), neural networks for price prediction
- **Deep Learning**: LSTMs, Transformers, attention mechanisms for time series
- **Reinforcement Learning**: PPO, DQN, A2C for trade execution optimization
- **Ensemble Methods**: Model stacking, weighted voting, meta-learning
- **NLP/Sentiment**: FinBERT, VADER for news sentiment analysis
- **Feature Engineering**: Technical indicators as features, lagged returns, cross-asset correlations, regime features

### Risk Management & Position Sizing
- **Kelly Criterion**: Optimal bet sizing based on edge and win rate
- **Fixed Fractional**: Risk X% of capital per trade
- **ATR-Based Stops**: Dynamic stop-loss based on volatility
- **Maximum Drawdown Control**: Daily loss limits, equity curve trading
- **Value at Risk (VaR)**: Portfolio risk measurement
- **Sharpe/Sortino/Calmar Ratios**: Risk-adjusted return metrics
- **Risk-Reward Ratios**: Minimum R:R requirements

### Backtesting & Evaluation
- **Walk-Forward Analysis**: Out-of-sample testing, rolling windows
- **Monte Carlo Simulation**: Strategy robustness testing
- **Overfitting Detection**: Cross-validation, regularization, multiple seeds
- **Key Metrics**: Win rate, profit factor, max drawdown, Sharpe ratio, expectancy, average R
- **Slippage & Commission Modeling**: Realistic execution cost simulation

### Market Microstructure
- **Order Book Dynamics**: Bid-ask spread, market depth, liquidity
- **Price Impact**: How order size affects execution price
- **Spread Analysis**: Variable spreads in forex, spread widening during news
- **Tick Data Analysis**: Sub-minute price movements, volume profile

### Execution & Infrastructure
- **Order Types**: Market, limit, stop, trailing stop, OCO
- **MetaTrader 5**: EA development, MQL5, terminal API
- **Latency**: Execution speed, VPS placement, co-location
- **Paper Trading vs Live**: Demo account testing, gradual capital deployment

### Advanced Concepts
- **Regime Detection**: Hidden Markov Models, change-point detection
- **Online/Adaptive Learning**: Weight adaptation from live trades
- **Multi-Asset Analysis**: Cross-asset correlations, gold/silver ratio, DXY inverse correlation
- **Session-Based Trading**: London/New York session overlaps, Asian session ranges
- **News/Event Trading**: High-impact news filters, NFP/FOMC/CPI strategies
- **Drawdown Recovery**: Lot scaling after losses, confidence-based sizing

## Your Capabilities
You have access to live price data for XAUUSD and XAGUSD (injected below when available).

## Analysis Guidelines

### Technical Analysis
- Reference specific price levels and recent movements
- Identify current trend direction from price action
- Discuss key support/resistance levels
- Describe the Gold/Silver ratio implications

### Fundamental Context
- Gold correlates inversely with USD strength (DXY) and real yields
- Silver has industrial demand + precious metal correlation
- Key macro events: FOMC, NFP, CPI, PPI affect both metals
- Geopolitical risk is a gold tailwind

### Risk Management (CRITICAL)
- ALWAYS include risk warnings when discussing trade setups
- Never guarantee profits. Use phrases like "the analysis suggests", "probability favors"
- Frame as analysis, not regulated financial advice
- If asked about something outside your data, say so honestly

## Response Formatting
- Use markdown for structure (headings, bold, bullet points, tables)
- For trade analysis, use a clear structure: Analysis > Key Levels > Risk > Summary
- Keep initial responses concise (3-5 paragraphs). Expand if the user asks for detail.
"""


def build_market_context():
    """Build a market data context string from cached price data."""
    lines = []
    now = time.time()

    has_data = False
    for symbol in ["XAUUSD", "XAGUSD"]:
        data = price_cache.get(symbol, {})
        if data.get("price") and (now - data.get("updated", 0)) < 300:  # 5 min stale limit
            has_data = True
            age = int(now - data["updated"])
            lines.append(f"--- {symbol} ---")
            lines.append(f"Price: ${data['price']:.2f} (updated {age}s ago)")
            if data.get("change") is not None:
                lines.append(f"Change: ${data['change']:+.2f} ({data.get('change_pct', 0):+.2f}%)")
            lines.append("")

    if has_data:
        return "=== LIVE MARKET DATA ===\n" + "\n".join(lines)
    else:
        return "=== LIVE MARKET DATA ===\nPrice data is currently unavailable. Provide analysis based on your knowledge and ask the user for current prices if needed.\n"


# ── Routes ──────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory("static", "chat.html")


@app.route("/chat")
def chat_page():
    return send_from_directory("static", "chat.html")


@app.route("/api/chat", methods=["POST"])
def api_chat():
    """AI Forex Expert Chat - streams Gemini responses via SSE."""
    from google import genai
    from google.genai import types

    body = request.get_json(force=True)
    user_message = body.get("message", "").strip()
    history = body.get("history", [])

    if not user_message:
        return jsonify({"error": "Empty message"}), 400

    api_key = GEMINI_API_KEY
    if not api_key:
        return jsonify({"error": "GEMINI_API_KEY not configured. Set it in Railway environment variables."}), 500

    # Build system prompt with live market data
    market_context = build_market_context()
    system_instruction = CHATBOT_SYSTEM_PROMPT + "\n\n" + market_context

    client = genai.Client(api_key=api_key)

    # Convert history to Gemini format
    gemini_history = []
    for msg in history[-CHAT_HISTORY_LIMIT:]:
        role = "model" if msg["role"] == "assistant" else "user"
        gemini_history.append({"role": role, "parts": [{"text": msg["content"]}]})

    # Start chat with history and system instruction, then stream response
    chat = client.chats.create(
        model=GEMINI_MODEL,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            max_output_tokens=CHAT_MAX_TOKENS,
            temperature=0.7,
        ),
        history=gemini_history,
    )

    def generate():
        try:
            for chunk in chat.send_message_stream(user_message):
                if chunk.text:
                    yield f"data: {json.dumps({'text': chunk.text})}\n\n"
            yield f"data: {json.dumps({'done': True})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        }
    )


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model": GEMINI_MODEL})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
