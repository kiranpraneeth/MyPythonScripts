"""Ticker-list helpers shared by both screeners."""


def normalize_ticker(t: str) -> str:
    """Wikipedia uses BRK.B; yfinance wants BRK-B."""
    return str(t).strip().upper().replace(".", "-")


def load_ticker_file(path: str) -> list:
    """One ticker per line; '#' starts a comment; commas/spaces also separate tickers."""
    tickers = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].replace(",", " ")
            tickers += [normalize_ticker(t) for t in line.split()]
    return list(dict.fromkeys(tickers))


def save_ticker_file(path: str, tickers: list, header: str = "") -> None:
    with open(path, "w", encoding="utf-8") as f:
        for line in header.splitlines():
            f.write(f"# {line}\n")
        f.write("\n".join(tickers) + ("\n" if tickers else ""))
