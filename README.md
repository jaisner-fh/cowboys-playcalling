# NFL Play-Calling Grades

A weekly grade of every NFL team's play calling, built first for Brian Schottenheimer's offense in Dallas. Every run and pass on 1st to 3rd down is split into three parts: the situation, the call, and the execution. The site shows where each team ranks, game by game, plus the run-on-first, pass-on-second pattern and the costliest calls of the season.

The page lives in `docs/` and is served by GitHub Pages. A GitHub Action re-grades the season every Tuesday and commits the new numbers, so the page updates itself and the history builds up in the repo.

## How the grade works

Expected points come from five models trained on every 1st to 3rd down run and pass from 2018 to 2025, one per call type: run under center, run from shotgun, pass under center, pass from shotgun, and QB sneak (2 yards or less). Each one knows down, distance, field position, score, clock, timeouts and both teams' rolling form over their previous 10 games.

For every snap:

| Piece | What it means |
| --- | --- |
| Situation | What the average call is worth in that spot |
| Call value | What the call actually made was expected to add over the average call (league average this season = 0) |
| Execution | What the play gained beyond what the call was expected to gain |
| EPA cost | The gap between the model's best call and the one made |

Situation + call value + execution adds up to the snap's actual EPA.

Other measures on the page:

- Sets of downs vs expected: share of 1st downs that became a new 1st down or TD, against a model of what was expected for the spot.
- Run-pass switching: pass rate over expected after a pass, minus after a run, in neutral situations. Further below zero means the next call flips more often, which makes it more predictable.
- First down: pass rate vs expected (nflverse pass probability for the same spot; scrambles count as pass calls), run and pass results, and call value split into 1st down vs 2nd and 3rd down, so a good later-down grade can't hide a bad first down.
- Run game by down: rush EPA and success rate on 1st, 2nd and 3rd down and on 1st down in and outside the red zone, the team vs the league with ranks, this season or the last two.
- Go, kick or punt: every 4th down graded by win probability. Going for it uses the conversion rate for that distance and spot plus the typical gain; kicking uses the make rate by distance, a kickoff after a make and the spot of the kick after a miss; punting uses where opponents start after punts from that spot. Calls under a point apart count as toss-ups.
- 4th and short play call: win probability given up vs the best choice of sneak, run or pass by formation on 4th and 1 or 2, with a small ball-spot adjustment from 2017 tracking data.

Tested out of sample (trained through 2024, scored on 2025 and 2026), calls the model preferred did better in real results. Known soft spots: it overrates passes on 2nd and 3rd and short, and it is a little high on under-center passes. Treat one snap as a flag to rewatch, not a verdict. One game's call value is small next to its execution. The season trend is the signal.

It grades the choice of call, not the design, the personnel or the read.

## Picking a team

The pages open on Dallas. The menu at the top switches to any team, and the link carries the choice, so `index.html?team=PHI` opens the Eagles and `defense.html?team=PHI` their defense. Each team's numbers are in one file, `docs/data/teams/<TEAM>.json`. League-wide numbers are in `season.json` and `def_season.json`.

## Defense page

`docs/defense.html` is a report card for the defense: EPA allowed against what an average defense would allow in the same spots against the same offenses, blitz, rush and box tendencies, and results by play-caller. Lower is better on that page.

It has no call grade. Models of the blitz, rush and box choice were tested out of sample (train 2022-24, score 2025-26) and predicted results slightly worse than ignoring the choice, so the page grades results and only describes tendencies.

The play-callers it compares come from `pipeline/callers.py`, described below.

## Callers page

`docs/callers.html` lists everyone who has called plays this season, offense and defense, with a grade, a 90% range and every midseason change. The names come from [Sam Hoppen's public file](https://github.com/samhoppen/NFL_public), pulled fresh each week. If it is wrong or late, add a line to `FIXES` at the top of `pipeline/callers.py`. `pipeline/callers_backup.csv` is used only when the download fails.

The grades describe a season, not a coach's ability: across 2020 to 2026, call value for the same caller on the same team had a 0.01 correlation from one year to the next.

The Style section comes from `pipeline/styles.py`: motion, play action, shotgun, no-huddle and run-pass switching for every caller, as percentiles. Those five carried over when callers changed teams (correlations of 0.34 to 0.56 from 2006 to 2026). Offense EPA per play did not (-0.12).

## Scores page

`docs/scores.html` projects every game in the league and puts the pick next to the Vegas line. `pipeline/scores.py` builds it from opponent-adjusted team ratings and the listed starting quarterbacks. In a 2018 to 2026 backtest it picked winners almost as well as the closing line and had no edge against the spread or total, so treat it as analysis, not betting advice.

Picks are saved in `docs/data/scores_log.json` and stop changing at kickoff. That file is the running record. Don't replace it with an older copy when uploading files by hand.

### Price log and pick record

`pipeline/prices.py` logs what each upcoming game costs to bet, in `docs/data/prices/`: sportsbook lines from nflverse whenever they move, and Kalshi's bid and ask on winners, spreads and totals every run. The Price log workflow (`.github/workflows/prices.yml`) runs it twice a day and once more on Sunday afternoons. DraftKings Predictions has no public feed that we know of, so its prices are logged by hand.

`pipeline/track.py` grades every pick by type of bet at the line and odds from when it was saved, and writes `model_record.json` (the table on the Scores page) and `model_picks.csv` (one row per pick). Picks saved before kickoff are kept apart from weeks filled in later.

The files in `docs/data/prices/` only grow. Don't replace them with older copies.

## Setup (one time)

1. Create a new repository on GitHub (public, so Pages is free) and upload everything in this folder. Keep the `.github` folder.
2. Settings > Pages: Source "Deploy from a branch", branch `main`, folder `/docs`. Save. The link shows up there in a minute or two. That's the link to send.
3. Settings > Actions > General > Workflow permissions: "Read and write permissions". Save.
4. Actions tab > Weekly grade > Run workflow, to make sure it runs end to end. It takes a few minutes the first time while it downloads past seasons.

After that it runs on its own every Tuesday at 11:30 AM Central, with a retry Wednesday.

## Run it yourself

```
pip install -r requirements.txt
bash run_weekly.sh
cd docs && python -m http.server 8000   # then open http://localhost:8000
```

## Files

| File | Does |
| --- | --- |
| `run_weekly.sh` | Runs every step below in order |
| `pipeline/fetch_data.py` | Downloads nflverse play-by-play, participation and FTN charting. Past seasons are cached, the current season is always refreshed |
| `pipeline/build_snaps.py` | Every 1st to 3rd down run and pass since 2018, with call type and each team's rolling form |
| `pipeline/call_value.py` | The five call models and the situation model. Scores every snap of the current season |
| `pipeline/build_fourth.py`, `fourth_model.py`, `grade_fourth.py` | The 4th-and-short play-choice grade |
| `pipeline/fourth_decisions.py` | The go, kick or punt grade for every 4th down |
| `pipeline/grades.py` | Rolls snaps up to team-game and season grades with ranks |
| `pipeline/export_site.py` | Writes the JSON files the page reads into `docs/data/` |
| `pipeline/defense.py` | The defensive report card and its data files |
| `pipeline/scores.py` | Projected scores, team ratings and the running record |
| `pipeline/prices.py` | The price log |
| `pipeline/track.py` | Grades every pick by type of bet |
| `docs/index.html`, `docs/defense.html`, `docs/scores.html` | The pages |
| `pipeline/callers.py` | Who calls plays for each team, and the callers page's grades |
| `pipeline/styles.py` | Style profiles for the callers page |
| `docs/teams.js` | Team names and the team menu |

## Next season

Before Week 1 of 2027: clear old lines from `FIXES` in `callers.py`, change `SEASON` in `run_weekly.sh` and `prices.yml` and the year ranges in `build_snaps.py`, `build_fourth.py` and `call_value.py` (train through 2026, score 2027), run `call_value.py` in `test` mode on the season just finished to reset the calibration offsets at the top of the scoring step, and bump the cache key in the workflow.

Data: [nflverse](https://github.com/nflverse/nflverse-data).
