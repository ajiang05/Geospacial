"""Fetch public daily closes (futures, grain ETFs, a few equities) for research/try_money.py."""
import time
from pathlib import Path

import pandas as pd
import requests

OUT = Path("data/raw/yahoo")
OUT.mkdir(parents=True, exist_ok=True)
for t in ["ZC=F", "ZS=F", "CORN", "SOYB", "WEAT", "ADM", "BG", "KEX"]:
    try:
        r = requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{t}",
                         params={"period1": 946684800, "period2": int(time.time()), "interval": "1d",
                                 "events": "div,split"},
                         headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
        j = r.json()["chart"]["result"][0]
        q = j["indicators"]["quote"][0]
        adj = j["indicators"].get("adjclose", [{}])[0].get("adjclose")
        df = pd.DataFrame({"close": q["close"], "adjclose": adj if adj else q["close"]},
                          index=pd.to_datetime(j["timestamp"], unit="s").normalize()).dropna()
        df.index.name = "date"
        df.to_csv(OUT / f"{t.replace('=', '_')}.csv")
        print(t, len(df), df.index[0].date(), df.index[-1].date())
    except Exception as e:
        print(t, "FAIL", repr(e)[:150])
