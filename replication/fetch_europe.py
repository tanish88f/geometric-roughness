#!/usr/bin/env python3
"""Fix 3 — replication rung (b): geography invariance on European equity sectors.

A curated cross-section of liquid, pre-2010-listed European large caps partitioned into the same 11
sectors, fetched via yfinance (Xetra/Euronext/LSE/SIX/etc. suffixes), EUR/GBP/CHF-denominated, 2010-2025.
Same structure as the U.S. panel, different geography. Tickers that fail to download are skipped; sectors
with <10 survivors are dropped by the pipeline (reported honestly). Writes europe/returns_log.csv and
europe/sector_map.csv for the frozen v27 pipeline."""
import os, sys, time
import numpy as np, pandas as pd

_AD = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(_AD, "europe"); os.makedirs(OUTDIR, exist_ok=True)
START, END = "2010-01-01", "2025-12-31"
MIN_COVERAGE = 0.90

UNIVERSE = {
 "Technology": ["SAP.DE","ASML.AS","STM.PA","IFX.DE","CAP.PA","DSY.PA","NOKIA.HE","ERIC-B.ST","LOGN.SW","TEMN.SW","ATO.PA","SOP.PA","HEXA-B.ST","ATE.PA"],
 "Financials": ["HSBA.L","BARC.L","LLOY.L","BNP.PA","GLE.PA","ACA.PA","DBK.DE","ISP.MI","UCG.MI","SAN.MC","BBVA.MC","INGA.AS","CS.PA","ALV.DE","MUV2.DE"],
 "HealthCare": ["NOVN.SW","ROG.SW","AZN.L","GSK.L","SAN.PA","NOVO-B.CO","BAYN.DE","FRE.DE","FME.DE","MRK.DE","SOON.SW","GN.CO"],
 "Energy": ["SHEL.L","BP.L","TTE.PA","ENI.MI","EQNR.OL","REP.MC","OMV.VI","FUM.HE","GALP.LS","NESTE.HE"],
 "Industrials": ["SIE.DE","AIR.PA","SU.PA","MTX.DE","SAF.PA","ABBN.SW","VOLV-B.ST","ATCO-A.ST","SAND.ST","LR.PA","PHIA.AS","RR.L","BA.L"],
 "ConsumerStaples": ["NESN.SW","ULVR.L","DGE.L","ABI.BR","BN.PA","HEIA.AS","RI.PA","RKT.L","BATS.L","IMB.L","CARL-B.CO","ORK.OL"],
 "ConsumerDiscretionary": ["MC.PA","RMS.PA","OR.PA","KER.PA","ADS.DE","VOW3.DE","BMW.DE","MBG.DE","CON.DE","ML.PA","BRBY.L","ITX.MC"],
 "Utilities": ["IBE.MC","ENEL.MI","EOAN.DE","RWE.DE","ENGI.PA","NG.L","SSE.L","VIE.PA","RED.MC","EDP.LS"],
 "Materials": ["RIO.L","GLEN.L","AAL.L","BAS.DE","AI.PA","HEI.DE","SY1.DE","CRH.L","SGO.PA","AKZA.AS"],
 "RealEstate": ["LAND.L","BLND.L","SGRO.L","GFC.PA","COV.PA","PSN.L","URW.PA","DLN.L","BBOX.L","WKL.AS"],
 "CommunicationServices": ["VOD.L","DTE.DE","ORA.PA","TEF.MC","TIT.MI","PUB.PA","WPP.L","RELX.L","VIV.PA","PSON.L"],
}

def main():
    all_t = sorted({t for v in UNIVERSE.values() for t in v})
    print(f"[europe] {len(all_t)} tickers, {len(UNIVERSE)} sectors, {START}..{END}", flush=True)
    import yfinance as yf
    closes = {}
    CH = 30
    for i in range(0, len(all_t), CH):
        chunk = all_t[i:i+CH]; t0 = time.time()
        try:
            df = yf.download(chunk, start=START, end=END, progress=False, auto_adjust=True, threads=True)
            cl = df["Close"] if isinstance(df.columns, pd.MultiIndex) else df[["Close"]].rename(columns={"Close": chunk[0]})
            for c in cl.columns:
                s = cl[c].dropna()
                if len(s) > 250: closes[c] = s
            print(f"[europe] chunk {i//CH+1}: {sum(1 for c in chunk if c in closes)}/{len(chunk)} ok, {time.time()-t0:.1f}s", flush=True)
        except Exception as e:
            print(f"[europe] chunk {i//CH+1} FAILED: {repr(e)[:140]}", flush=True)
    if not closes:
        print("[europe] FATAL: nothing downloaded"); sys.exit(2)
    px = pd.DataFrame(closes).sort_index()
    logret = np.log(px).diff()
    keep = [c for c in logret.columns if logret[c].notna().mean() >= MIN_COVERAGE]
    logret = logret[keep].dropna(how="all")
    rows, kept = [], {}
    for sec, tks in UNIVERSE.items():
        surv = [t for t in tks if t in keep]; kept[sec] = surv
        for t in surv: rows.append({"ticker": t, "sector": sec})
    smap = pd.DataFrame(rows)
    logret.to_csv(os.path.join(OUTDIR, "returns_log.csv")); smap.to_csv(os.path.join(OUTDIR, "sector_map.csv"), index=False)
    print(f"[europe] survivors {len(keep)}; span {logret.index.min().date()}..{logret.index.max().date()} ({len(logret)} days)", flush=True)
    for s, v in kept.items():
        print(f"   {s:24} {len(v):2d}" + ("  << under 10" if len(v) < 10 else ""), flush=True)
    print(f"[europe] sectors usable (>=10): {sum(1 for v in kept.values() if len(v)>=10)}/11", flush=True)

if __name__ == "__main__":
    main()
