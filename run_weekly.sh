#!/usr/bin/env bash
# Full weekly run: download data, re-grade the season, write the site's data files.
set -euo pipefail
cd "$(dirname "$0")"
SEASON=2026
DATA=${DATA_DIR:-data}; WORK=${WORK_DIR:-work}
mkdir -p "$DATA" "$WORK/grades"
P=pipeline
python $P/fetch_data.py "$DATA" $SEASON
echo "== snaps";        python $P/build_snaps.py "$DATA" "$DATA" "$WORK/snaps.parquet"
echo "== call value";   python $P/call_value.py "$WORK/snaps.parquet" full "$WORK/scored.parquet"
echo "== 4th & short";  python $P/build_fourth.py "$DATA" "$WORK/fourth_snaps.parquet" > "$WORK/log_fourth_build.txt"
python $P/fourth_model.py "$WORK/fourth_snaps.parquet" "$WORK/fourth_model.parquet" > "$WORK/log_fourth_model.txt"
python $P/grade_fourth.py "$WORK/fourth_model.parquet" "$WORK/fourth.parquet" > "$WORK/log_fourth_grade.txt"
echo "== go/kick/punt"; python $P/fourth_decisions.py "$DATA" "$WORK/decisions.parquet" $SEASON > "$WORK/log_decisions.txt"
echo "== grades";       python $P/grades.py "$WORK/snaps.parquet" "$WORK/scored.parquet" "$WORK/fourth.parquet" "$WORK/grades" > "$WORK/log_grades.txt"
echo "== site";         python $P/export_site.py "$WORK/scored.parquet" "$WORK/grades" "$WORK/fourth.parquet" docs/data "$WORK/decisions.parquet" "$DATA"
echo "== callers";      python $P/callers.py list "$DATA"
echo "== defense";      python $P/defense.py "$WORK/snaps.parquet" "$DATA" docs/data
python $P/callers.py page "$DATA" "$WORK/scored.parquet" docs/data
python $P/styles.py "$DATA" docs/data $SEASON || echo "styles step failed; the other pages still update"
echo "== scores";       python $P/scores.py "$DATA" docs/data $SEASON || echo "scores step failed; the other pages still update"
echo "== prices";       python $P/prices.py "$DATA" docs/data $SEASON || echo "prices step failed; the other pages still update"
echo "== pick record";  python $P/track.py "$DATA" docs/data $SEASON || echo "pick record step failed; the other pages still update"
