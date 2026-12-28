"""Go / kick / punt: grade every 4th-down decision of the current season by win probability.
Args: data_dir out.parquet

For each 4th down the expected win probability of each option is worked out from:
  - a win-probability model fit to match nflverse's vegas_wp (2024 on, current kickoff rules),
  - a conversion model for going for it (yards to go, field position), with the typical extra gain on a conversion,
  - a field-goal make model by distance (2022 on),
  - a punt model for where the opponent starts (2022 on),
  - the measured median start after a kickoff under the 2025-26 kickoff rules.
Cost = best option's win probability minus the chosen option's, in percentage points.
"""
import sys, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

D, OUT = sys.argv[1], sys.argv[2]
SEASON = int(sys.argv[3]) if len(sys.argv) > 3 else 2026
ELAPSED = 6  # seconds a 4th-down play takes off the clock
cols = ['game_id','play_id','season','week','posteam','defteam','home_team','down','ydstogo','yardline_100','goal_to_go','score_differential',
        'game_seconds_remaining','half_seconds_remaining','posteam_timeouts_remaining','defteam_timeouts_remaining','home_opening_kickoff',
        'spread_line','vegas_wp','play_type','qtr','time','fourth_down_converted','yards_gained','touchdown','field_goal_result','kick_distance',
        'kickoff_attempt','punt_blocked','desc','qb_kneel']
p = pd.concat([pd.read_parquet(f'{D}/pbp{y}.parquet', columns=cols) for y in range(2019, SEASON + 1)], ignore_index=True)
p['ishome'] = (p.posteam == p.home_team).astype(int)
p['receive_2h_ko'] = ((p.qtr <= 2) & (((p.ishome == 1) & (p.home_opening_kickoff == 0)) | ((p.ishome == 0) & (p.home_opening_kickoff == 1)))).astype(int)
p['pspread'] = np.where(p.ishome == 1, p.spread_line, -p.spread_line)
hist = p[p.season < SEASON]

# 1. win probability, emulating nflverse vegas_wp
F = ['score_differential','game_seconds_remaining','half_seconds_remaining','yardline_100','down','ydstogo','goal_to_go',
     'posteam_timeouts_remaining','defteam_timeouts_remaining','receive_2h_ko','ishome','pspread']
t = p[p.down.notna() & p.vegas_wp.notna() & p.play_type.isin(['run','pass','punt','field_goal','qb_kneel','qb_spike']) & (p.season >= 2024)]
wpm = HistGradientBoostingRegressor(max_depth=8, learning_rate=0.05, max_iter=1500, min_samples_leaf=50, random_state=0).fit(t[F], t.vegas_wp)
print('win prob model: mean abs error vs nflverse', round(float(np.abs(wpm.predict(t[F]) - t.vegas_wp).mean()), 4))

# 2. going for it
go = hist[(hist.down == 4) & hist.play_type.isin(['run','pass'])].copy()
go['conv'] = go.fourth_down_converted.fillna(0).astype(int)
go['ytg'] = go.ydstogo.clip(upper=15)
cm = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, min_samples_leaf=80, monotonic_cst=[-1, 0], random_state=0)
cm.fit(go[['ytg','yardline_100']], go.conv)
extra = (go[go.conv == 1].assign(x=lambda d: d.yards_gained - d.ydstogo).groupby(go.ytg.clip(upper=10)).x.median().clip(lower=0))
print('go attempts', len(go), 'conversion', round(go.conv.mean(), 3))

# 3. field goals
fg = hist[(hist.play_type == 'field_goal') & (hist.season >= 2022) & hist.kick_distance.notna()]
fgm = LogisticRegression().fit(np.c_[fg.kick_distance, fg.kick_distance ** 2], (fg.field_goal_result == 'made').astype(int))
def p_fg(dist): return np.where(dist > 68, 0.0, fgm.predict_proba(np.c_[dist, dist ** 2])[:, 1])

# 4. punts: where does the opponent start (their yardline_100)?
q = p[(p.season >= 2022) & (p.season < SEASON)].copy()
q['next_pos'] = q.groupby('game_id').posteam.shift(-1); q['next_yl'] = q.groupby('game_id').yardline_100.shift(-1); q['next_down'] = q.groupby('game_id').down.shift(-1)
pu = q[(q.play_type == 'punt') & (q.punt_blocked != 1) & (q.next_pos == q.defteam) & (q.next_down == 1)]
pm = HistGradientBoostingRegressor(max_depth=3, max_iter=200, min_samples_leaf=100, random_state=0).fit(pu[['yardline_100']], pu.next_yl)
ko = q[(q.kickoff_attempt == 1) & (q.season >= 2025) & (q.next_down == 1) & (q.next_pos == q.posteam)]  # nflverse lists the receiving team as posteam on kickoffs
KO_YL = float(ko.next_yl.median()) if len(ko) else 70.0
print('punts', len(pu), '| opp start after a punt from own 29/own 40/opp 45:', pm.predict(pd.DataFrame({'yardline_100': [71, 60, 45]})).round(1), '| median start after kickoff (their yardline_100)', KO_YL)

# grade the current season
cur = p[(p.season == SEASON) & (p.down == 4) & p.play_type.isin(['run','pass','field_goal','punt']) & (p.qb_kneel != 1)].copy()
cur = cur[cur.vegas_wp.notna()].reset_index(drop=True)
cur['choice'] = np.where(cur.play_type.isin(['run','pass']), 'Go', np.where(cur.play_type == 'field_goal', 'Kick', 'Punt'))
n = len(cur)
def state(sd, yl, down, ytg, flip):
    """Hypothetical next state. flip=True: the other team has the ball; returns the original offense's win probability."""
    s = pd.DataFrame({'score_differential': np.where(flip, -sd, sd), 'game_seconds_remaining': (cur.game_seconds_remaining - ELAPSED).clip(lower=0),
                      'half_seconds_remaining': (cur.half_seconds_remaining - ELAPSED).clip(lower=0), 'yardline_100': yl, 'down': down, 'ydstogo': ytg,
                      'goal_to_go': (np.asarray(ytg) >= np.asarray(yl)).astype(int),
                      'posteam_timeouts_remaining': np.where(flip, cur.defteam_timeouts_remaining, cur.posteam_timeouts_remaining),
                      'defteam_timeouts_remaining': np.where(flip, cur.posteam_timeouts_remaining, cur.defteam_timeouts_remaining),
                      'receive_2h_ko': np.where(flip, np.where(cur.qtr <= 2, 1 - cur.receive_2h_ko, 0), cur.receive_2h_ko),
                      'ishome': np.where(flip, 1 - cur.ishome, cur.ishome), 'pspread': np.where(flip, -cur.pspread, cur.pspread)})
    w = np.clip(wpm.predict(s[F]), 0, 1)
    return np.where(flip, 1 - w, w)
ones = np.ones(n); sd = cur.score_differential.values; yl = cur.yardline_100.values; ytg = cur.ydstogo.values
# go
pconv = cm.predict_proba(pd.DataFrame({'ytg': cur.ydstogo.clip(upper=15), 'yardline_100': cur.yardline_100}))[:, 1]
new_yl = yl - ytg - cur.ydstogo.clip(upper=10).map(extra).fillna(0).values
td = new_yl <= 0
wp_td = state(sd + 7, KO_YL * ones, ones, 10 * ones, True)
wp_first = state(sd, np.clip(new_yl, 1, 99), ones, np.minimum(10, np.clip(new_yl, 1, 99)), False)
wp_succ = np.where(td, wp_td, wp_first)
wp_fail = state(sd, np.clip(100 - yl, 1, 99), ones, 10 * ones, True)
cur['p_convert'] = pconv
cur['wp_go'] = pconv * wp_succ + (1 - pconv) * wp_fail
# kick
dist = yl + 18
cur['p_fg'] = p_fg(dist)
wp_make = state(sd + 3, KO_YL * ones, ones, 10 * ones, True)
wp_miss = state(sd, np.clip(100 - np.maximum(yl + 7, 20), 1, 80), ones, 10 * ones, True)
cur['wp_kick'] = np.where(dist <= 68, cur.p_fg * wp_make + (1 - cur.p_fg) * wp_miss, np.nan)
# punt (only from your own side of the opponent's 35)
opp_start = pm.predict(cur[['yardline_100']])
cur['wp_punt'] = np.where(yl >= 35, state(sd, np.clip(opp_start, 1, 99), ones, 10 * ones, True), np.nan)
opts = cur[['wp_go','wp_kick','wp_punt']].rename(columns={'wp_go': 'Go', 'wp_kick': 'Kick', 'wp_punt': 'Punt'})
cur['best'] = opts.idxmax(axis=1)
cur['wp_best'] = opts.max(axis=1)
cur['wp_chosen'] = np.select([cur.choice == 'Go', cur.choice == 'Kick'], [cur.wp_go, cur.wp_kick], cur.wp_punt)
cur['wp_chosen'] = cur.wp_chosen.fillna(cur.wp_best)  # e.g. a punt from inside the 35: no estimate, no cost
cur['cost'] = 100 * (cur.wp_best - cur.wp_chosen)
srt = np.sort(opts.fillna(-1).values, axis=1)
cur['margin'] = 100 * (srt[:, -1] - srt[:, -2])          # how clear the best option is
cur['decided'] = (cur.vegas_wp < 0.02) | (cur.vegas_wp > 0.98)
cur.loc[cur.decided, 'cost'] = 0.0
cur.to_parquet(OUT)
lg = cur[~cur.decided]
print('graded 4th downs', len(cur), '| model says go on', round((lg.best == 'Go').mean(), 3), '| teams went for it', round((lg.choice == 'Go').mean(), 3))
print('when model says go by 2+ pts, teams go', round((lg[(lg.best == 'Go') & (lg.margin >= 2)].choice == 'Go').mean(), 3))
