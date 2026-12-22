"""Grades every pick the score model makes, by type of bet, into docs/data/model_record.json and model_picks.csv.

Each finished game is graded at the line saved with the pick, using the odds logged closest to that moment.
Weeks filled in after the fact are kept apart from picks saved before kickoff.
Points better than close: how far the final line moved toward our side after the pick was saved.
Args: data_dir  site_data_dir  season"""
import sys, os, json, math
import pandas as pd
RAW, OUT, SEASON = sys.argv[1], sys.argv[2], int(sys.argv[3])
picks = json.load(open(f'{OUT}/scores_games.json')); log = json.load(open(f'{OUT}/scores_log.json'))
G = pd.read_csv(f'{RAW}/games.csv', low_memory=False); G = G[(G.season == SEASON) & G.result.notna()].set_index('game_id')
rd = lambda n: pd.read_csv(f'{OUT}/prices/{n}_{SEASON}.csv', parse_dates=['time']) if os.path.exists(f'{OUT}/prices/{n}_{SEASON}.csv') else None
LN, KA = rd('lines'), rd('kalshi')
win = lambda o: o / 100 if o > 0 else 100 / -o
be = lambda o: 1 / (1 + win(o))

def odds(p, col, at, *same):
    """Odds when the pick was saved: the last logged row by then, else the nearest later one, else the final odds if the line never moved."""
    if at is not None and LN is not None:
        z = LN[LN.game_id == p['id']]
        for c, v in same: z = z[z[c] == v]
        z = z[z[col].notna()]
        if len(z): b = z[z.time <= at]; return float((b.iloc[-1] if len(b) else z.iloc[0])[col])
    f = G.loc[p['id']]
    return float(f[col]) if pd.notna(f[col]) and all(f[c] == v for c, v in same) else (-110. if same else None)

out = []
for p in picks:
    if p['id'] not in G.index or p['line'] is None: continue
    f = G.loc[p['id']]; live = int(p['live']); at = pd.Timestamp(log[p['id']]['saved']) if live else None
    def add(bet, pick, line, o, score, close=None, cost=None):
        score = float(score); w = (score > 0) - (score < 0)
        out.append(dict(week=p['week'], game=p['id'], live=live, bet=bet, pick=pick, line=line, odds=o, cost=cost, result='WPL'[1 - w],
            profit=None if o is None and cost is None else round((1 / cost - 1 if cost else win(o)) if w > 0 else -1. if w < 0 else 0., 4), clv=close))
    gap = p['margin'] - p['line']
    if gap:
        s = 1 if gap > 0 else -1; side = 'home' if s > 0 else 'away'
        add('spread', p[side], -s * p['line'], odds(p, side + '_spread_odds', at, ('spread_line', p['line'])), s * (f.result - p['line']), s * (f.spread_line - p['line']) if live else None)
        o = odds(p, side + '_moneyline', at)
        if o: add('moneyline', p[side], None, o, s * f.result)
        if live and KA is not None:       # the same moneyline side at Kalshi: first price seen after the pick was saved, plus the taker fee
            k = KA[(KA.game_id == p['id']) & (KA.market == 'winner') & (KA.team == p[side]) & (KA.time >= at)]
            if len(k): a = float(k.iloc[0].yes_ask); add('kalshi', p[side], None, None, s * f.result, cost=round(a + .07 * a * (1 - a), 4))
    gap = p['points'] - p['total_line'] if p['total_line'] is not None else 0
    if gap:
        s = 1 if gap > 0 else -1
        add('total', 'over' if s > 0 else 'under', p['total_line'], odds(p, 'over_odds' if s > 0 else 'under_odds', at, ('total_line', p['total_line'])), s * (f.total - p['total_line']), s * (f.total_line - p['total_line']) if live else None)
    for s, side in ((1, 'home'), (-1, 'away')):       # legs that fit the teaser rule; this one doesn't use the model
        l = s * p['line']
        if 7.5 <= l <= 8.5 or -2.5 <= l <= -1.5: add('teaser_leg', p[side], 6 - l, None, s * f.result - l + 6)

T = pd.DataFrame(out, columns=['week', 'game', 'live', 'bet', 'pick', 'line', 'odds', 'cost', 'result', 'profit', 'clv'])
T.to_csv(f'{OUT}/model_picks.csv', index=False, lineterminator='\n')
def rec(bet, live):
    z = T[(T.bet == bet) & (T.live == live)]; w, l, n = int((z.result == 'W').sum()), int((z.result == 'L').sum()), len(z)
    r = dict(bet=bet, live=live, w=w, l=l, p=n - w - l, win=None, need=None, ret=None, clv=None)
    if not w + l: return r
    r['win'] = round(w / (w + l), 4)
    if bet == 'teaser_leg': r.update(need=round(math.sqrt(120 / 220), 4), ret=round(r['win'] ** 2 * 220 / 120 - 1, 4))      # as two-team teasers at -120
    else: r.update(need=round(float(z.cost.mean() if bet == 'kalshi' else z.odds.map(be).mean()), 4), ret=round(float(z.profit.mean()), 4))
    if z.clv.notna().any(): r['clv'] = round(float(z.clv.mean()), 2)
    return r
B = ['spread', 'total', 'moneyline', 'kalshi', 'teaser_leg']
R = [rec(b, v) for v in (1, 0) for b in B if v or b != 'kalshi']
json.dump(dict(season=SEASON, through=int(T.week.max()) if len(T) else None, rows=R), open(f'{OUT}/model_record.json', 'w'), separators=(',', ':'), allow_nan=False)
for r in R: print(r)
