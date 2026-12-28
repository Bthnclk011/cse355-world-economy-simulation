/* The iterative solvers of analysis/icio/solvers.py, for the browser. tests/test_demo.py checks that both
   need the same number of rounds. B = I - T; every method starts from zero and stops when the relative
   error against the reference solution falls below tol. */
function iterate(step, n, ref, tol, maxit, keep) {
  const norm = v => Math.sqrt(v.reduce((s, a) => s + a * a, 0)), scale = norm(ref);
  let x = new Array(n).fill(0), e = 1;
  const err = [], path = [];
  for (let k = 1; k <= maxit; k++) {
    x = step(x);
    e = norm(x.map((v, i) => v - ref[i])) / scale;
    if (k <= keep) { err.push(e); path.push(x); }
    if (e < tol) return { rounds: k, err, path, last: e };
    if (!(e < 1e8)) break;
  }
  return { rounds: null, err, path, last: e };
}

function solvers(T, b) {
  const n = b.length, B = T.map((r, i) => r.map((v, j) => (i === j ? 1 : 0) - v));
  const dot = (r, x) => { let s = 0; for (let j = 0; j < n; j++) s += r[j] * x[j]; return s; };
  const sor = w => x => {
    x = x.slice();
    for (let i = 0; i < n; i++) x[i] += w * (b[i] - dot(B[i], x)) / B[i][i];   // uses values updated this round
    return x;
  };
  return {
    round: x => T.map((r, i) => dot(r, x) + b[i]),
    jacobi: x => x.map((v, i) => v + (b[i] - dot(B[i], x)) / B[i][i]),
    gs: sor(1), sor
  };
}

if (typeof module !== "undefined") module.exports = { iterate, solvers };
