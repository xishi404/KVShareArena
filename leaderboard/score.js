// Leaderboard score used by index.html and test_score.cjs.
// Score = w * Quality + (1 - w) * Speed for every method, ranked in one list.
// Memory is compared in a separate table and is not scored. Reference rows are not scored.
(function (root) {
  'use strict';

  function score(row, w) {
    if (row.group === 'reference' || typeof row.quality !== 'number' || typeof row.speed !== 'number') return null;
    return w * row.quality + (1 - w) * row.speed;
  }

  function ranked(methods, w) {
    return methods
      .filter(m => m.group !== 'reference')
      .map(m => Object.assign({}, m, {score: score(m, w)}))
      .sort((a, b) => (b.score - a.score) || (b.quality - a.quality) || a.name.localeCompare(b.name));
  }

  const api = {score, ranked};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.KVAScore = api;
})(typeof window !== 'undefined' ? window : globalThis);
