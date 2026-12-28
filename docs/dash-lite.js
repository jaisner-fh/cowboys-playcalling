/* A small stand-in for the Claude dashboard runtime: loads the JSON files in data/,
   runs each registered drawing on load, on resize and when the selected game changes. */
(function () {
  const store = {}, calcs = {}, draws = {}, listeners = [];
  let params = {};
  const FILES = window.DASH_FILES || ['meta', 'season'], TEAM_FILES = window.DASH_TEAM_FILES || ['team_weeks', 'pattern', 'by_down', 'costly_calls', 'thin_calls', 'game_calls', 'team_fourth', 'team_decisions', 'run_by_down', 'off_callers'];
  FILES.concat(TEAM_FILES).forEach((f) => { store[f] = { status: 'loading', data: [] }; });

  function runAll() {
    listeners.forEach((fn) => { try { fn(); } catch (e) { console.error(e); } });
    Object.keys(draws).forEach((name) => redraw(name));
  }
  function redraw(name) {
    document.querySelectorAll('[data-draw="' + name + '"]').forEach((el) => {
      if (el.closest('[hidden]')) return;
      try { draws[name](el); } catch (e) { console.error(name, e); }
    });
  }

  window.dash = {
    colors: ['var(--c-dal)', 'var(--c-2)', 'var(--c-3)'],
    data(id) {
      if (calcs[id]) {
        const ins = calcs[id].inputs.map((i) => window.dash.data(i));
        const bad = ins.find((x) => x.status !== 'ok');
        if (bad) return { status: bad.status, data: null };
        return { status: 'ok', data: calcs[id].fn(...ins.map((x) => x.data)) };
      }
      return store[id] || { status: 'missing', data: [] };
    },
    calc(id, spec) { calcs[id] = spec; },
    draw(name, fn) { if (fn) draws[name] = fn; else redraw(name); },
    onData(fn) { listeners.push(fn); },
    params() { return Object.assign({}, params); },
    setParams(p) { params = Object.assign({}, params, p); runAll(); },
    resetParams() { params = {}; runAll(); },
    setLink() {}
  };

  function start() {
    const get = (path) => fetch('data/' + path + '.json', { cache: 'no-cache' }).then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); });
    const team = get('teams/' + window.TEAM.id)
      .then((b) => TEAM_FILES.forEach((f) => { store[f] = b[f] === undefined ? { status: 'error', data: [] } : { status: 'ok', data: b[f] }; }))
      .catch(() => TEAM_FILES.forEach((f) => { store[f] = { status: 'error', data: [] }; }));
    Promise.all([team].concat(FILES.map((f) => get(f)
      .then((d) => { store[f] = { status: 'ok', data: d }; })
      .catch(() => { store[f] = { status: 'error', data: [] }; }))))
      .then(runAll);
    let w = window.innerWidth, t = null;
    window.addEventListener('resize', () => {
      if (Math.abs(window.innerWidth - w) < 4) return;
      w = window.innerWidth; clearTimeout(t); t = setTimeout(runAll, 120);
    });
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start); else start();
})();
