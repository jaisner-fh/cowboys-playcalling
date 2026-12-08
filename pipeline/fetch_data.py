"""Download nflverse data. History (2018-2025) is downloaded once and cached; the current season is always refreshed."""
import sys, os, urllib.request
D = sys.argv[1]; SEASON = int(sys.argv[2]) if len(sys.argv) > 2 else 2026
BASE = 'https://github.com/nflverse/nflverse-data/releases/download'
os.makedirs(D, exist_ok=True)
jobs = []
for y in range(2018, SEASON + 1):
    jobs.append((f'pbp/play_by_play_{y}.parquet', f'pbp{y}.parquet', y == SEASON))
for y in range(2018, SEASON):          # participation (box, personnel) is published after each season
    jobs.append((f'pbp_participation/pbp_participation_{y}.parquet', f'part{y}.parquet', False))
for y in range(2022, SEASON + 1):      # FTN charting starts in 2022
    jobs.append((f'ftn_charting/ftn_charting_{y}.parquet', f'ftn{y}.parquet', y == SEASON))
for src, dst, fresh in jobs:
    path = f'{D}/{dst}'
    if os.path.exists(path) and not fresh: continue
    urllib.request.urlretrieve(f'{BASE}/{src}', path + '.tmp'); os.replace(path + '.tmp', path)
    print('downloaded', dst, os.path.getsize(path) // 1024, 'KB')
