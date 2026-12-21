#!/bin/zsh
# Weekday pipeline: S&P 500 stock screen -> options-ready picks -> cash-secured put screen.
# Reports land in reports/YYYY-MM-DD/. Run during US market hours so option quotes are live.
set -u
cd "$(dirname "$0")/.." || exit 1
CAPITAL="${CAPITAL:-100000}"
D="reports/$(date +%F)"
mkdir -p "$D"
PY=.venv/bin/python

echo "[$(date)] stock screen start"
$PY stock_screener.py --watchlist sp500 --quiet --throttle 0.2 \
  --export "$D/stocks.csv" --export-html "$D/stocks.html" \
  --emit-tickers "$D/picks.txt" --emit-min-score 5 > "$D/stocks.log" 2>&1
echo "[$(date)] stock screen exit=$?"

if [ -s "$D/picks.txt" ]; then
  $PY options_screener.py --tickers-file "$D/picks.txt" --capital "$CAPITAL" \
    --export-html "$D/csp.html" > "$D/csp.log" 2>&1
  echo "[$(date)] options screen exit=$?"
else
  echo "no picks file; skipping options screen"
fi
echo "[$(date)] done -> $D"
