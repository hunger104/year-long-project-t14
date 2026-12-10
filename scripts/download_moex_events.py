"""Скачивает из MOEX ISS справочные данные для проверки выборки.

1. data/raw/splits.csv            — официальный список сплитов и консолидаций (statistics/engines/stock/splits);
2. data/raw/imoex_composition.csv — состав IMOEX с весами на первый торговый день каждого месяца
                                    (statistics/engines/stock/markets/index/analytics/IMOEX).
Токен MOEX_TOKEN берется из .env в корне репозитория или на уровень выше.
"""
import argparse
import os
import time
import warnings
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.exceptions import InsecureRequestWarning
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
ISS = "https://iss.moex.com/iss/"
START = "2018-01-01"


def load_token() -> str | None:
    if env_token := os.environ.get("MOEX_TOKEN"):
        return env_token.strip().strip("\"'")
    for env in (ROOT / ".env", ROOT.parent / ".env"):
        if env.exists():
            for line in env.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith("MOEX_TOKEN"):
                    return line.split("=", 1)[1].strip().strip("\"'")
    return None


def make_session() -> requests.Session:
    retry = Retry(
        total=5,
        read=5,
        connect=3,
        backoff_factor=0.5,
        status_forcelist=(429, 500, 502, 503, 504),
    )
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    if token := load_token():
        session.headers["Authorization"] = f"Bearer {token}"
    return session


session = make_session()


def iss(path: str, table: str, **params) -> pd.DataFrame:
    url = ISS + path
    query = {"iss.meta": "off", **params}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", InsecureRequestWarning)
            r = session.get(url, params=query, timeout=30)
    except requests.exceptions.SSLError:
        session.verify = False
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", InsecureRequestWarning)
            r = session.get(url, params=query, timeout=30)
    r.raise_for_status()
    t = r.json()[table]
    return pd.DataFrame(t["data"], columns=t["columns"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Загрузка справочников MOEX ISS")
    parser.add_argument("--splits-only", action="store_true", help="Скачать только splits.csv")
    args = parser.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)

    splits = iss("statistics/engines/stock/splits.json", "splits")
    splits.to_csv(RAW / "splits.csv", index=False)
    print(f"splits.csv: {len(splits)} событий")

    if args.splits_only:
        return

    frames = []
    for month in pd.date_range(START, pd.Timestamp.today(), freq="MS"):
        for shift in range(10):  # 1-е число может быть выходным: берем первый торговый день месяца
            day = month + pd.Timedelta(days=shift)
            a = iss("statistics/engines/stock/markets/index/analytics/IMOEX.json", "analytics",
                    date=day.strftime("%Y-%m-%d"), limit=100)
            time.sleep(0.2)
            if not a.empty:
                frames.append(a[["tradedate", "ticker", "shortnames", "weight"]])
                break
    comp = pd.concat(frames).drop_duplicates(["tradedate", "ticker"])
    comp.to_csv(RAW / "imoex_composition.csv", index=False)
    print(f"imoex_composition.csv: {comp['tradedate'].nunique()} дат, {comp['ticker'].nunique()} тикеров")


if __name__ == "__main__":
    main()
