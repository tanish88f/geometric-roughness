"""Download daily prices of U.S. stocks that are not in the main sample, for the second sample.

The script tries the names in UNIVERSE below, large companies in the same eleven sectors. The 208 that had data are
listed in data/sector_map_us_replication.csv. They are companies that are large today, so the sample carries
survivorship bias. Five of the 208 (AVB, BK, EA, EQR, WBD) were no longer available in December 2026, so
data/panel_us_new.csv is built from 203.
Writes returns_log.csv (daily log returns) and sector_map.csv, which stay out of the repository.
"""
import os, sys, time
import numpy as np, pandas as pd

_AD = os.path.dirname(os.path.abspath(__file__))
START, END = "2010-01-01", "2025-12-31"
MIN_COVERAGE = 0.90   # drop a ticker with < 90% non-missing over its span

# Curated large-cap constituents per SPDR sector, chosen liquid + listed before 2010 (full-history),
# a fresh cross-section distinct in composition from the original panel. >=10 survivors/sector needed.
UNIVERSE = {
 "Technology": ["AAPL","MSFT","INTC","CSCO","ORCL","IBM","QCOM","TXN","ADBE","NVDA","AMD","MU","ADI","AMAT","HPQ","ACN","CRM","INTU","KLAC","LRCX"],
 "Financials": ["JPM","BAC","WFC","C","GS","MS","USB","PNC","AXP","BLK","SCHW","COF","BK","TRV","MET","PRU","AIG","ALL","CB","CME"],
 "HealthCare": ["JNJ","PFE","MRK","ABT","TMO","UNH","AMGN","GILD","LLY","BMY","MDT","DHR","CI","CVS","ISRG","SYK","BDX","BIIB","HUM","ZBH"],
 "Energy": ["XOM","CVX","COP","SLB","EOG","OXY","VLO","HAL","WMB","DVN","HES","APA","MRO","OKE","NOV","FTI","RRC","PXD","CNX","BKR"],
 "Industrials": ["GE","HON","UNP","UPS","BA","CAT","MMM","LMT","DE","EMR","GD","NOC","CSX","NSC","FDX","ITW","ETN","PH","ROK","RTX"],
 "ConsumerStaples": ["PG","KO","PEP","WMT","COST","MO","PM","CL","KMB","GIS","SYY","STZ","HSY","K","CAG","CLX","MKC","ADM","TGT","KR"],
 "ConsumerDiscretionary": ["AMZN","HD","MCD","NKE","LOW","SBUX","TJX","BKNG","F","ROST","YUM","MAR","DHI","LEN","GPC","AZO","ORLY","BBY","EBAY","WHR"],
 "Utilities": ["NEE","DUK","SO","D","AEP","EXC","SRE","XEL","PEG","ED","WEC","ES","AEE","FE","ETR","PPL","CMS","DTE","CNP","NI"],
 "Materials": ["LIN","APD","SHW","ECL","FCX","NEM","DD","NUE","VMC","MLM","PPG","IFF","ALB","CF","MOS","EMN","CE","IP","AVY","SEE"],
 "RealEstate": ["AMT","PLD","CCI","EQIX","PSA","SPG","O","WELL","AVB","EQR","DLR","VTR","BXP","ARE","HST","KIM","REG","FRT","ESS","MAA"],
 "CommunicationServices": ["GOOGL","VZ","T","DIS","CMCSA","NFLX","EA","TTWO","OMC","IPG","DISH","CHTR","TMUS","LYV","NWSA","FOXA","WBD","PARA"],
}

def main():
    all_t = sorted({t for v in UNIVERSE.values() for t in v})
    print(f"[fetch] {len(all_t)} tickers across {len(UNIVERSE)} sectors, {START}..{END}", flush=True)
    import yfinance as yf
    closes = {}
    CH = 40
    for i in range(0, len(all_t), CH):
        chunk = all_t[i:i+CH]; t0 = time.time()
        try:
            df = yf.download(chunk, start=START, end=END, progress=False, auto_adjust=True, threads=True)
            cl = df["Close"] if isinstance(df.columns, pd.MultiIndex) else df[["Close"]].rename(columns={"Close": chunk[0]})
            for c in cl.columns:
                s = cl[c].dropna()
                if len(s) > 0:
                    closes[c] = s
            print(f"[fetch] chunk {i//CH+1}: {len(chunk)} req, {sum(1 for c in chunk if c in closes)} ok, {time.time()-t0:.1f}s", flush=True)
        except Exception as e:
            print(f"[fetch] chunk {i//CH+1} FAILED: {repr(e)[:160]}", flush=True)
    if not closes:
        print("[fetch] FATAL: nothing downloaded"); sys.exit(2)

    px = pd.DataFrame(closes).sort_index()
    logret = np.log(px).diff()
    # coverage filter over each column's own span
    keep = [c for c in logret.columns if logret[c].notna().mean() >= MIN_COVERAGE]
    logret = logret[keep].dropna(how="all")
    # sector map for survivors; enforce >=10/sector
    rows, kept_by_sec = [], {}
    for sec, tks in UNIVERSE.items():
        surv = [t for t in tks if t in keep]
        kept_by_sec[sec] = surv
        for t in surv:
            rows.append({"ticker": t, "sector": sec})
    smap = pd.DataFrame(rows)
    dropped_secs = {s: len(v) for s, v in kept_by_sec.items() if len(v) < 10}

    rpath = os.path.join(_AD, "returns_log.csv"); spath = os.path.join(_AD, "sector_map.csv")
    logret.to_csv(rpath); smap.to_csv(spath, index=False)
    print(f"[fetch] survivors: {len(keep)} tickers; date span {logret.index.min().date()}..{logret.index.max().date()} "
          f"({len(logret)} days)", flush=True)
    for s, v in kept_by_sec.items():
        print(f"   {s:24} {len(v):2d}" + ("   << under 10!" if len(v) < 10 else ""), flush=True)
    if dropped_secs:
        print(f"[fetch] WARNING sectors under min-sec-size 10: {dropped_secs}", flush=True)
    print(f"[fetch] wrote {rpath} and {spath}", flush=True)

if __name__ == "__main__":
    main()
