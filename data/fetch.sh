#!/bin/bash
# resumable: one parquet per month, four columns only
cd "$(dirname "$0")" || exit 1
folder=2026-12-24
B=https://huggingface.co/datasets/SII-WANGZJ/Polymarket_data/resolve/v2026-12-24.1/$folder
if [ -f manifest.json ] && { [ -e markets.parquet ] || compgen -G 'trades/*.parquet' >/dev/null; }; then
    old=$(uv run -q --no-project --python 3.12 python -c 'import json; print(json.load(open("manifest.json"))["folder"])') || exit 1
    if [ "$old" != "$folder" ]; then
        printf 'Existing parquet files belong to folder %s, but this script is pinned to %s. Move the existing data aside before fetching.\n' "$old" "$folder" >&2
        exit 1
    fi
fi
curl -fsSL -o manifest.json.part "$B/manifest.json" && mv manifest.json.part manifest.json || exit 1
mkdir -p trades || exit 1
[ -s markets.parquet ] || { curl -sfL --retry 5 -o m.part $B/markets.parquet && mv m.part markets.parquet; } || exit 1
uv run -q --no-project --python 3.12 --with duckdb python - "$B/quant.parquet" <<'P'
import duckdb,sys,os,time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone as z
u=sys.argv[1]; c=duckdb.connect()
c.sql("install httpfs; load httpfs; set memory_limit='6GB'; set threads=6; set http_retries=8; set http_retry_wait_ms=2000; set enable_progress_bar=false; set preserve_insertion_order=false")
ms=[(y,m) for y in range(2022,2027) for m in range(1,13) if (y,m)>=(2022,11)]
def fetch(month):
    y,m=month
    o=f"trades/{y}-{m:02d}.parquet"
    if os.path.exists(o): return 0
    worker=c.cursor()
    a=int(datetime(y,m,1,tzinfo=z.utc).timestamp()); b=int(datetime(y+m//12,m%12+1,1,tzinfo=z.utc).timestamp())
    for t in range(5):
        try:
            s=time.time()
            worker.sql(f"copy (select market_id::int market_id,price::float price,timestamp ts,usd_amount::float usd from '{u}' where timestamp>={a} and timestamp<{b}) to '{o}.part' (format parquet,compression zstd)")
            os.rename(o+'.part',o); print(o,round(os.path.getsize(o)/1e6),'MB',round(time.time()-s),'s',flush=True); return 0
        except Exception as e: print(o,'try',t,str(e)[:200],flush=True); time.sleep(60)
    return 1
with ThreadPoolExecutor(max_workers=2) as pool:
    sys.exit(max(pool.map(fetch,ms)))
P
