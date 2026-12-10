"""Скачивает дивиденды с dohod.ru для всех бумаг из config/universe.csv.

Результат: data/raw/dividends.csv (сырые данные, не правим).
Парсинг как в futures-calc: страница https://www.dohod.ru/ik/analytics/dividend/{ticker},
третья таблица левой колонки. Строки с пометкой "(прогноз)" сохраняются с is_forecast=1.
"""
from html.parser import HTMLParser
import time
import warnings
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

try:
    from bs4 import BeautifulSoup
except ImportError:
    BeautifulSoup = None

ROOT = Path(__file__).resolve().parents[1]
UNIVERSE = ROOT / "config" / "universe.csv"
OUT = ROOT / "data" / "raw" / "dividends.csv"
URL = "https://www.dohod.ru/ik/analytics/dividend/{ticker}"


class _DohodTableParser(HTMLParser):
    """Извлекает строки 3-й таблицы внутри #leftside-col без зависимости от bs4."""

    def __init__(self) -> None:
        super().__init__()
        self._left_depth = 0
        self._table_idx = 0
        self._in_target_table = False
        self._table_depth = 0
        self._in_tr = False
        self._in_td = False
        self._curr_row: list[str] = []
        self._curr_cell: list[str] = []
        self.rows: list[list[str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_dict = dict(attrs)
        if self._left_depth == 0:
            if attr_dict.get("id") == "leftside-col":
                self._left_depth = 1
            return

        self._left_depth += 1
        if tag == "table":
            if self._table_depth == 0:
                self._table_idx += 1
                if self._table_idx == 3:
                    self._in_target_table = True
            self._table_depth += 1
        elif self._in_target_table and self._table_depth == 1:
            if tag == "tr":
                self._in_tr = True
                self._curr_row = []
            elif tag == "td" and self._in_tr:
                self._in_td = True
                self._curr_cell = []

    def handle_endtag(self, tag: str) -> None:
        if self._left_depth == 0:
            return
        if self._in_target_table and self._table_depth == 1:
            if tag == "td" and self._in_td:
                self._curr_row.append("".join(self._curr_cell).strip())
                self._in_td = False
            elif tag == "tr" and self._in_tr:
                if self._curr_row:
                    self.rows.append(self._curr_row)
                self._in_tr = False
        if tag == "table" and self._table_depth > 0:
            self._table_depth -= 1
            if self._table_depth == 0:
                self._in_target_table = False
        self._left_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._in_td:
            self._curr_cell.append(data)


def _extract_rows(content: bytes) -> list[list[str]]:
    if BeautifulSoup is not None:
        soup = BeautifulSoup(content, "html.parser")
        table = soup.select_one("#leftside-col > table:nth-of-type(3)")
        if table is None:
            return []
        return [
            [c.text.strip() for c in tr.find_all("td")]
            for tr in table.find_all("tr")[1:]
        ]
    parser = _DohodTableParser()
    parser.feed(content.decode("utf-8", errors="replace"))
    return parser.rows


def parse_ticker(secid: str, session: requests.Session | None = None) -> list[dict]:
    getter = session.get if session is not None else requests.get
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = getter(URL.format(ticker=secid.lower()), verify=False, timeout=30)
    if r.status_code == 404:
        return []
    r.raise_for_status()
    rows = []
    for td in _extract_rows(r.content):
        if len(td) < 4:
            continue
        rows.append({
            "secid": secid,
            "announce_date": td[0],
            "registry_close_date": td[1].split()[0],
            "is_forecast": int("прогноз" in td[1].lower()),
            "year_for_account": td[2],
            "div": td[3].split()[0],
        })
    return rows


def main() -> None:
    universe = pd.read_csv(UNIVERSE)
    retry = Retry(total=3, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504))
    rows, empty = [], []
    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=retry))
        for secid in universe["secid"]:
            got = parse_ticker(secid, session=session)
            if not got:
                empty.append(secid)
            rows += got
            print(f"{secid}: {len(got)} строк")
            time.sleep(0.3)

    df = pd.DataFrame(rows)
    df["announce_date"] = pd.to_datetime(df["announce_date"], format="%d.%m.%Y", errors="coerce")
    df["registry_close_date"] = pd.to_datetime(df["registry_close_date"], format="%d.%m.%Y", errors="coerce")
    df["year_for_account"] = pd.to_numeric(df["year_for_account"], errors="coerce")
    df["div"] = pd.to_numeric(df["div"], errors="coerce")
    df = df.sort_values(["secid", "registry_close_date"]).reset_index(drop=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"\nСохранено {len(df)} строк в {OUT}")
    print("Без страницы/таблицы:", empty)


if __name__ == "__main__":
    main()
