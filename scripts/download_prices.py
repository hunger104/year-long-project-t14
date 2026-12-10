import argparse
from pathlib import Path
import warnings

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.exceptions import InsecureRequestWarning
from urllib3.util.retry import Retry

OLD_TICKERS = ["YNDX", "TCSG", "FIVE", "HHRU", "AGRO", "MAIL", "CIAN"]


def _make_session() -> requests.Session:
    retry = Retry(
        total=5,
        read=5,
        connect=3,
        backoff_factor=0.5,
        status_forcelist=(429, 500, 502, 503, 504),
    )
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def _get_json(session: requests.Session, url: str, params: dict, timeout: int = 30) -> dict:
    try:
        response = session.get(url, params=params, timeout=timeout)
    except requests.exceptions.SSLError:
        session.verify = False
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", InsecureRequestWarning)
            response = session.get(url, params=params, timeout=timeout)
    response.raise_for_status()
    return response.json()


def fetch_share_prices(ticker: str, start_date: str, end_date: str, limit: int = 100) -> list[dict]:
    """Загружает исторические торговые данные с MOEX ISS API.

    Args:
        ticker (str): Тикер компании
        start_date (str): Начальная дата формата YYYY-MM-DD
        end_date (str): Конечная дата формата YYYY-MM-DD
        limit (int): Лимит на загрузку строк в одном прогоне цикла. Defaults to 100.

    Returns:
        list[dict]: Возвращает список словарей, один словарь = одна запись о торгах за определенную дату.
    """

    url = f'https://iss.moex.com/iss/history/engines/stock/markets/shares/boards/TQBR/securities/{ticker}.json'
    all_rows = []
    start = 0
    params = {
        "from": start_date,
        "till": end_date,
        "limit": limit,
        "start": start
    }
    with _make_session() as session:
        while True:
            try:
                data = _get_json(session, url, params=params, timeout=30)
                rows = data['history']['data'] # строки данных за торговый день конкретной акции
                columns = data['history']['columns'] # названия колонок к этим данным
                rows_col = [dict(zip(columns, row)) for row in rows] # делаем список словарей
                all_rows.extend(rows_col) # Добавляем построчно в общий список
            except requests.exceptions.RequestException:
                print("Ошибка сетевой загрузки данных!")
                raise

            params['start'] += limit

            total = data['history.cursor']['data'][0][1]
            if params['start'] >= total: # если start >= total (всего доступных строк по запросу)
                break

        if len(all_rows) != data['history.cursor']['data'][0][1]:
            print('Ошибка: Данные полностью не загрузились.')
            raise ValueError(f"{ticker}: ожидалось {total} строк, получено {len(all_rows)}")

    return all_rows




def prepare_share_prices(data: list[dict]) -> pd.DataFrame:
    """Преобразовывает данные в конечную таблицу

    Args:
        data (list[dict]): Поступающие данные

    Returns:
        pd.DataFrame: Итоговый форматированный датафрейм
    """
    if not data:
        df = pd.DataFrame(columns=["trade_date", "boardid",
                                   "secid", "open",
                                   "high", "low",
                                   "close", "volume",
                                   "value", "numtrades"
                                   ])
    else:
        df = pd.DataFrame(data)
        df = df[['TRADEDATE', 'BOARDID', 'SECID', 'OPEN', 'HIGH', 'LOW', 'CLOSE', 'VOLUME', 'VALUE', 'NUMTRADES']]
        df = df.rename(columns={'TRADEDATE': "trade_date",
                                'BOARDID': "boardid",
                                'SECID': "secid",
                                'OPEN': "open",
                                'HIGH': "high",
                                'LOW': "low",
                                'CLOSE': "close",
                                'VOLUME': "volume",
                                'VALUE': "value",
                                'NUMTRADES': "numtrades"
                                })

    return df


def download_tickers(tickers: list[str], out: Path, start_date: str, end_date: str) -> None:
    df_data = []
    for ticker in tickers:
        data = fetch_share_prices(ticker, start_date, end_date)
        df = prepare_share_prices(data)
        df_data.append(df)
        print(f"{ticker}: загружено {len(df)} строк")

    result = pd.concat(df_data, ignore_index=True)
    result = result.sort_values(by=["secid", "trade_date"]).reset_index(drop=True)

    dupl = result.duplicated(subset=["trade_date", "boardid", "secid"]).sum()
    if dupl > 0:
        print(f"В DataFrame есть {dupl} дубликатов по ключу trade_date + boardid + secid.")

    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out, index=False, encoding="UTF-8")
    print(f"В файле {out.name} {len(result)} строк")
    print("Размер таблицы:", result.shape)
    print("Количество акций:", result["secid"].nunique())
    print("Первая дата:", result["trade_date"].min())
    print("Последняя дата:", result["trade_date"].max())
    print("Дубликаты:", dupl)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Загрузка дневных котировок с MOEX ISS (TQBR)")
    parser.add_argument(
        "--old-tickers",
        action="store_true",
        help="Загрузить только историю старых тикеров до редомициляции в data/raw/prices_old_tickers.csv",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Загрузить и основной universe (prices_daily.csv), и старые тикеры (prices_old_tickers.csv)",
    )
    args = parser.parse_args()

    BASE = Path(__file__).resolve().parent.parent
    universe_path = BASE / "config" / "universe.csv"
    DATE_START = "2018-01-01"
    DATE_END = "2026-11-02"

    if not args.old_tickers or args.all:
        universe = pd.read_csv(universe_path)
        tickers = universe[universe["boardid"] == "TQBR"]["secid"].tolist()
        if not tickers:
            raise ValueError("В universe.csv не найдены акции с режимом торгов TQBR")
        download_tickers(tickers, BASE / "data" / "raw" / "prices_daily.csv", DATE_START, DATE_END)

    if args.old_tickers or args.all:
        download_tickers(OLD_TICKERS, BASE / "data" / "raw" / "prices_old_tickers.csv", DATE_START, DATE_END)

