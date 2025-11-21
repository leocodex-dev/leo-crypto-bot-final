import os
import asyncio
from datetime import datetime

import ccxt
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from telegram import Bot

# =========================================================
#  AYARLAR
# =========================================================

BOT_TOKEN = "8344324797:AAGmevkNwEzukdzfY2Kco72OC8jWvbv-530"
CHAT_ID = "7163678719"

SYMBOLS = ["BTC/USDT", "ETH/USDT"]
TIMEFRAMES = ["1h", "4h", "1d"]  # 1 saat, 4 saat, günlük

LOOP_SECONDS = 3600  # her 1 saatte bir tam rapor

# AI yorumlama için OpenAI key (opsiyonel, yoksa AI kısmı pasif kalır)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()

# Borsa
exchange = ccxt.binance({"enableRateLimit": True})

# Klasörler
os.makedirs("logs", exist_ok=True)
os.makedirs("history", exist_ok=True)
os.makedirs("charts", exist_ok=True)

bot = Bot(token=BOT_TOKEN)


# =========================================================
#  YARDIMCI: OHLC ÇEK
# =========================================================
def fetch_ohlcv(symbol: str, timeframe: str, limit: int = 200) -> pd.DataFrame:
    ohlcv = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(
        ohlcv,
        columns=["timestamp", "open", "high", "low", "close", "volume"],
    )
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    return df


# =========================================================
#  YARDIMCI: İNDİKATÖRLER
# =========================================================
def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    close = df["close"]

    # EMA
    df["EMA20"] = close.ewm(span=20, adjust=False).mean()
    df["EMA50"] = close.ewm(span=50, adjust=False).mean()

    # RSI
    delta = close.diff()
    gain = np.where(delta > 0, delta, 0)
    loss = np.where(delta < 0, -delta, 0)
    roll_up = pd.Series(gain).rolling(14).mean()
    roll_down = pd.Series(loss).rolling(14).mean()
    rs = roll_up / roll_down
    df["RSI"] = 100 - (100 / (1 + rs))

    # MACD
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_SIGNAL"] = df["MACD"].ewm(span=9, adjust=False).mean()

    return df


# =========================================================
#  RSI + MACD DİVERGENCE (UYUMSUZLUK) TESPİTİ
# =========================================================
def detect_divergence(df: pd.DataFrame) -> str:
    """
    Çok basit bir uyumsuzluk yaklaşımı:
    - Son ~30 mum içinde iki dip/tepe arası kıyas
    """
    text_parts = []

    # Sadece son 40 mum üzerinde çalış
    d = df.tail(40).reset_index(drop=True)

    # Price / RSI için dip arayalım
    lows = d["close"].rolling(3).min()
    rsi = d["RSI"]

    # Son iki belirgin dip
    dip_idx = []
    for i in range(1, len(lows) - 1):
        if lows[i] < lows[i - 1] and lows[i] < lows[i + 1]:
            dip_idx.append(i)
    if len(dip_idx) >= 2:
        i1, i2 = dip_idx[-2], dip_idx[-1]
        p1, p2 = d.loc[i1, "close"], d.loc[i2, "close"]
        r1, r2 = rsi[i1], rsi[i2]

        # Fiyat daha düşük dip yapıyor ama RSI daha yüksek dip yapıyorsa → Boğa uyumsuzluğu
        if p2 < p1 and r2 > r1:
            text_parts.append("🟢 Boğa RSI uyumsuzluğu (fiyat düşüyor, RSI toparlıyor).")

        # Fiyat daha yüksek dip ama RSI daha düşük dip → Ayı uyumsuzluğu
        if p2 > p1 and r2 < r1:
            text_parts.append("🔴 Ayı RSI uyumsuzluğu (fiyat toparlıyor, RSI zayıflıyor).")

    # MACD için basit kesişim yorumu
    if d["MACD"].iloc[-1] > d["MACD_SIGNAL"].iloc[-1]:
        text_parts.append("🟢 MACD sinyal çizgisinin ÜSTÜNDE (yukarı momentum).")
    else:
        text_parts.append("🔴 MACD sinyal çizgisinin ALTINDA (aşağı momentum).")

    return "\n".join(text_parts)


# =========================================================
#  AL – SAT – BEKLE SİNYAL TEYİDİ
# =========================================================
def decide_action(last_row: pd.Series) -> str:
    rsi = last_row["RSI"]
    ema20 = last_row["EMA20"]
    ema50 = last_row["EMA50"]
    macd = last_row["MACD"]
    macd_sig = last_row["MACD_SIGNAL"]

    # AL sinyali: trend yukarı + MACD yukarı + RSI 30–60 bandı
    if ema20 > ema50 and macd > macd_sig and 30 < rsi < 60:
        return "AL"

    # SAT sinyali: trend aşağı + MACD aşağı + RSI 40–80 bandı
    if ema20 < ema50 and macd < macd_sig and 40 < rsi < 80:
        return "SAT"

    # Aşırı uçlar
    if rsi < 25:
        return "AL (Aşırı satım bölgesi)"
    if rsi > 75:
        return "SAT (Aşırı alım bölgesi)"

    return "BEKLE"


# =========================================================
#  GRAFİK ÇİZ VE KAYDET
# =========================================================
def create_chart(symbol: str, df: pd.DataFrame, timeframe: str) -> str:
    # Son 80 mum
    d = df.tail(80)

    plt.figure(figsize=(10, 6))

    # Fiyat + EMA’ler
    plt.subplot(2, 1, 1)
    plt.plot(d["timestamp"], d["close"], label="Close")
    plt.plot(d["timestamp"], d["EMA20"], label="EMA20")
    plt.plot(d["timestamp"], d["EMA50"], label="EMA50")
    plt.title(f"{symbol} - {timeframe} Fiyat")
    plt.xticks(rotation=45)
    plt.legend()

    # RSI
    plt.subplot(2, 1, 2)
    plt.plot(d["timestamp"], d["RSI"], label="RSI", linewidth=1)
    plt.axhline(30, color="green", linestyle="--", linewidth=0.8)
    plt.axhline(70, color="red", linestyle="--", linewidth=0.8)
    plt.title("RSI")
    plt.xticks(rotation=45)
    plt.legend()

    plt.tight_layout()

    filename = f"charts/{symbol.replace('/', '_')}_{timeframe}.png"
    plt.savefig(filename)
    plt.close()

    return filename


# =========================================================
#  AI YORUMLAMA (OPSİYONEL)
# =========================================================
def ai_comment(all_text: str) -> str | None:
    if not OPENAI_API_KEY:
        return None

    try:
        import openai

        openai.api_key = OPENAI_API_KEY

        prompt = (
            "Aşağıda BTC ve ETH için çok detaylı teknik analiz çıktılarını görüyorsun. "
            "Bunları profesyonel trader gibi özetle, risk seviyesini, genel trendi ve "
            "kısa/orta vadeli stratejiyi açıkla. Yanıtı Türkçe ve net ver.\n\n"
            + all_text
        )

        resp = openai.ChatCompletion.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Profesyonel kripto trader ve risk analisti gibi cevap ver."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=600,
        )

        return resp.choices[0].message["content"]
    except Exception as e:
        return f"AI yorumlama sırasında hata oluştu: {e}"


# =========================================================
#  TELEGRAM YARDIMCI FONKSİYONLAR
# =========================================================
async def send_text(text: str):
    await asyncio.to_thread(bot.send_message, chat_id=CHAT_ID, text=text, parse_mode="Markdown")


async def send_photo(path: str, caption: str | None = None):
    with open(path, "rb") as f:
        await asyncio.to_thread(bot.send_photo, chat_id=CHAT_ID, photo=f, caption=caption)


# =========================================================
#  ANA ANALİZ + RAPOR
# =========================================================
async def run_full_analysis():
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    header = f"🚀 *LeoCodex BTC/ETH Kripto Risk Analiz Botu*\n_Zaman: {now}_\n\n"
    full_plain_text = ""  # AI için sade metin

    alarm_messages = []

    report = header

    for symbol in SYMBOLS:
        report += f"============================\n*{symbol}*\n"
        full_plain_text += f"=== {symbol} ===\n"

        for tf in TIMEFRAMES:
            try:
                df = fetch_ohlcv(symbol, tf)
                df = add_indicators(df)
                last = df.iloc[-1]

                action = decide_action(last)
                divergence = detect_divergence(df)

                price = last["close"]
                rsi = float(last["RSI"])
                ema20 = float(last["EMA20"])
                ema50 = float(last["EMA50"])
                macd = float(last["MACD"])
                macd_sig = float(last["MACD_SIGNAL"])

                # Metin
                part = f"""
⏱ *Timeframe:* {tf}
Fiyat: `{price:.2f}`
EMA20 / EMA50: `{ema20:.2f}` / `{ema50:.2f}`
RSI: `{rsi:.2f}`
MACD / Signal: `{macd:.4f}` / `{macd_sig:.4f}`

Sinyal Teyidi: *{action}*
Uyumsuzluk & Momentum:
{divergence}
"""
                report += part + "\n"
                full_plain_text += part + "\n"

                # Alarm: RSI çok düşük veya çok yüksek
                if rsi < 20:
                    alarm_messages.append(
                        f"🚨 *AŞIRI SATIM ALARMI* — {symbol} {tf} RSI: {rsi:.2f}"
                    )
                if rsi > 80:
                    alarm_messages.append(
                        f"🚨 *AŞIRI ALIM ALARMI* — {symbol} {tf} RSI: {rsi:.2f}"
                    )

                # Log & history
                log_line = f"{datetime.now()} | {symbol} | {tf} | Price={price} | RSI={rsi:.2f} | Action={action}"
                with open(f"logs/{symbol.replace('/', '_')}_{tf}.log", "a") as f:
                    f.write(log_line + "\n")
                with open(f"history/{symbol.replace('/', '_')}.txt", "a") as f:
                    f.write(log_line + "\n")

                # Grafik oluştur (1h ve 4h için)
                if tf in ["1h", "4h"]:
                    chart_path = create_chart(symbol, df, tf)
                    await send_photo(
                        chart_path,
                        caption=f"{symbol} {tf} grafik – EMA & RSI görünümü",
                    )

            except Exception as e:
                err = f"⚠️ {symbol} {tf} analizinde hata: {e}"
                report += err + "\n"
                full_plain_text += err + "\n"

    # Ana raporu gönder
    await send_text(report)

    # Alarm mesajları (varsa)
    if alarm_messages:
        alarm_block = "\n".join(alarm_messages)
        await send_text(f"🚨 *RSI ALARMLARI*\n\n{alarm_block}")

    # AI yorum (opsiyonel)
    ai_result = ai_comment(full_plain_text)
    if ai_result:
        await send_text(f"🧠 *AI Yorum (Strateji Özeti)*\n\n{ai_result}")


# =========================================================
#  ANA DÖNGÜ
# =========================================================
async def main():
    while True:
        try:
            await run_full_analysis()
        except Exception as e:
            await send_text(f"❗ Bot ana döngü hatası: `{e}`")
        await asyncio.sleep(LOOP_SECONDS)


if __name__ == "__main__":
    asyncio.run(main())
