/* Which team the page is about (?team=PHI, Dallas by default), how to name it, and the picker.
   Text like {Team}, {team}, {team's}, {Adj} and {Nick} in the pages is filled in from here. */
(function () {
  const N = { ARI: 'Arizona|Cardinals', ATL: 'Atlanta|Falcons', BAL: 'Baltimore|Ravens', BUF: 'Buffalo|Bills', CAR: 'Carolina|Panthers', CHI: 'Chicago|Bears', CIN: 'Cincinnati|Bengals', CLE: 'Cleveland|Browns',
    DAL: 'Dallas|Cowboys', DEN: 'Denver|Broncos', DET: 'Detroit|Lions', GB: 'Green Bay|Packers', HOU: 'Houston|Texans', IND: 'Indianapolis|Colts', JAX: 'Jacksonville|Jaguars', KC: 'Kansas City|Chiefs',
    LA: 'Los Angeles|Rams', LAC: 'Los Angeles|Chargers', LV: 'Las Vegas|Raiders', MIA: 'Miami|Dolphins', MIN: 'Minnesota|Vikings', NE: 'New England|Patriots', NO: 'New Orleans|Saints', NYG: 'New York|Giants', NYJ: 'New York|Jets',
    PHI: 'Philadelphia|Eagles', PIT: 'Pittsburgh|Steelers', SEA: 'Seattle|Seahawks', SF: 'San Francisco|49ers', TB: 'Tampa Bay|Buccaneers', TEN: 'Tennessee|Titans', WAS: 'Washington|Commanders' };
  const ask = (new URLSearchParams(location.search).get('team') || '').toUpperCase(), code = ask === 'LAR' ? 'LA' : ask, id = N[code] ? code : 'DAL';
  const [city, nick] = N[id].split('|'), two = /^(New York|Los Angeles)$/.test(city);      // two teams share these cities, so use the nickname
  const T = window.TEAM = { id, Nick: nick, Full: city + ' ' + nick, Adj: two ? nick : city, Team: two ? 'The ' + nick : city, team: two ? 'the ' + nick : city, "team's": two ? 'the ' + nick + "'" : city + "'s",
    ranks: two ? 'rank' : 'ranks', was: two ? 'were' : 'was' };
  window.teamUrl = (t, page) => (page || location.pathname.split('/').pop() || 'index.html') + (t === 'DAL' ? '' : '?team=' + t);
  const fill = (s) => s.replace(/\{([A-Za-z']+)\}/g, (m, k) => T[k] || m);
  document.addEventListener('DOMContentLoaded', () => {
    const w = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT, { acceptNode: (n) => (n.parentNode.tagName === 'SCRIPT' ? 2 : 1) });
    while (w.nextNode()) if (w.currentNode.data.includes('{')) w.currentNode.data = fill(w.currentNode.data);
    document.querySelectorAll('[aria-label*="{"]').forEach((e) => e.setAttribute('aria-label', fill(e.getAttribute('aria-label'))));
    if (document.documentElement.dataset.title) document.title = fill(document.documentElement.dataset.title);
    document.querySelectorAll('.pc-nav a').forEach((a) => a.setAttribute('href', teamUrl(id, a.getAttribute('href'))));
    const sel = document.getElementById('team-pick');
    if (sel) {
      sel.replaceChildren(...Object.keys(N).map((k) => new Option(N[k].replace('|', ' '), k)).sort((a, b) => a.text.localeCompare(b.text)));
      sel.value = id; sel.onchange = () => { location.href = teamUrl(sel.value); };
      window.addEventListener('pageshow', () => { sel.value = id; });
    }
  });
})();
