"""Price log: what every upcoming NFL game cost to bet, several times a week.

Two append-only files in docs/data/prices/:
  lines_<season>.csv   sportsbook spread, total and moneyline from nflverse, one row each time a game's numbers change
  kalshi_<season>.csv  Kalshi's best bid and ask on winners, spreads and totals, every run (public feed, no login)
In a Kalshi spread row, team wins by more than line. In a total row, team is blank and the game goes over line.
YES costs the ask. NO (the other side) costs 1 minus the bid. Trading fees are not included.
Games already started are skipped. If Kalshi can't be reached, the sportsbook lines are still saved.
Args: data_dir  site_data_dir  season"""
import sys, os, re, csv, json, time, urllib.request, urllib.parse, datetime as dt
from zoneinfo import ZoneInfo
import pandas as pd
RAW, OUT, SEASON = sys.argv[1], sys.argv[2] + '/prices', int(sys.argv[3])
GAMES = 'https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv'
KALSHI = 'https://external-api.kalshi.com/trade-api/v2/markets'
DAYS = 8
FIX = {'OAK': 'LV', 'SD': 'LAC', 'STL': 'LA'}
ALIAS = {'LA': ['LA', 'LAR'], 'JAX': ['JAX', 'JAC'], 'WAS': ['WAS', 'WSH'], 'ARI': ['ARI', 'AZ']}
ET = ZoneInfo('America/New_York')
now = dt.datetime.now(dt.timezone.utc); stamp = now.isoformat(timespec='minutes')
os.makedirs(RAW, exist_ok=True); os.makedirs(OUT, exist_ok=True)

def get(url):
    for i in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'cowboys-playcalling'}), timeout=30) as r: return r.read()
        except Exception:
            if i == 2: raise
            time.sleep(3 * (i + 1))
def append(path, cols, rows):
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        if new: w.writerow(cols)
        w.writerows(rows)

open(f'{RAW}/games.csv', 'wb').write(get(GAMES))
g = pd.read_csv(f'{RAW}/games.csv', low_memory=False).replace({'home_team': FIX, 'away_team': FIX})
g = g[(g.season == SEASON) & g.result.isna()].copy()
g['kick'] = [dt.datetime.fromisoformat(f"{a}T{b if isinstance(b, str) else '13:00'}").replace(tzinfo=ET) for a, b in zip(g.gameday, g.gametime)]
g = g[[now < k < now + dt.timedelta(days=DAYS) for k in g.kick]]

# ---- sportsbook lines: a new row only when something moved
L = ['spread_line', 'home_spread_odds', 'away_spread_odds', 'total_line', 'over_odds', 'under_odds', 'home_moneyline', 'away_moneyline']
path = f'{OUT}/lines_{SEASON}.csv'
last = {} if not os.path.exists(path) else {k: tuple(v) for k, v in pd.read_csv(path).drop_duplicates('game_id', keep='last').set_index('game_id')[L].fillna(-9999).astype(float).iterrows()}
rows = []
for r in g[g.spread_line.notna()].itertuples():
    v = [getattr(r, c) for c in L]
    if last.get(r.game_id) != tuple(-9999. if pd.isna(x) else float(x) for x in v): rows.append([stamp, r.game_id] + ['' if pd.isna(x) else x for x in v])
if rows: append(path, ['time', 'game_id'] + L, rows)
print('lines: new rows', len(rows), 'of', len(g), 'games')

# ---- Kalshi
events = {}
for r in g.itertuples():
    for a in ALIAS.get(r.away_team, [r.away_team]):
        for h in ALIAS.get(r.home_team, [r.home_team]):
            for off in (-1, 0, 1):          # the date in the ticker can differ from the listed day by one
                d = r.kick.date() + dt.timedelta(days=off); events[f'{d:%y%b%d}'.upper() + a + h] = r
def parse(m, kind):
    """One market -> row, or None if it is not one of this week's games."""
    p = m['ticker'].split('-'); r = events.get(p[1]) if len(p) > 2 else None
    if r is None: return None
    ask, bid = float(m.get('yes_ask_dollars') or 0), float(m.get('yes_bid_dollars') or 0)
    if not .02 < ask < .99: return None
    team = line = ''
    if kind != 'total':
        code = re.match(r'[A-Z]+', p[2]); team = next((t for t in (r.home_team, r.away_team) if code and code[0] in ALIAS.get(t, [t])), None)
        if team is None: return None
    if kind != 'winner':
        line = m.get('floor_strike')
        if line is None:
            t = re.search(r'over (\d+(?:\.\d+)?)', ' '.join(str(m.get(k) or '') for k in ('title', 'yes_sub_title')), re.I); line = t and float(t[1])
        if line is None: return None
    return [stamp, r.game_id, kind, team, line, bid, ask, m.get('volume_fp', '')]
if events:
    out = []
    try:
        for kind, series in (('winner', 'KXNFLGAME'), ('spread', 'KXNFLSPREAD'), ('total', 'KXNFLTOTAL')):
            cur, seen = '', 0
            while True:
                j = json.loads(get(KALSHI + '?' + urllib.parse.urlencode({'series_ticker': series, 'status': 'open', 'limit': 200, **({'cursor': cur} if cur else {})})))
                ms = j.get('markets') or []; seen += len(ms); out += [x for x in (parse(m, kind) for m in ms) if x]
                cur = j.get('cursor')
                if not cur or not ms: break
            print('kalshi', kind, 'open markets', seen)
    except Exception as e: print('Kalshi step stopped early:', e)
    if out: append(f'{OUT}/kalshi_{SEASON}.csv', ['time', 'game_id', 'market', 'team', 'line', 'yes_bid', 'yes_ask', 'volume'], out)
    print('kalshi: rows saved', len(out), 'games', len({x[1] for x in out}), 'of', len(g))
