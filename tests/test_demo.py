"""The browser solvers of the demo must behave like the Python solvers."""
import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECK = """
const { iterate, solvers } = require(process.argv[1]);
const data = JSON.parse(require("fs").readFileSync(0, "utf8")), out = {};
for (const [name, q] of Object.entries(data)) {
  const s = solvers(q.T, q.b), go = f => iterate(f, q.b.length, q.ref, 1e-10, 5000, 0).rounds;
  out[name] = { round: go(s.round), jacobi: go(s.jacobi), gs: go(s.gs), sor: go(s.sor(q.best)), diverged: go(s.sor(2.05)) };
}
console.log(JSON.stringify(out));
"""


class DemoTests(unittest.TestCase):
    def setUp(self):
        page = (ROOT / "demo" / "index.html").read_text(encoding="utf-8")
        self.data = json.loads(re.search(r"^const DATA = (.*);$", page, re.M).group(1))

    def test_expected_rounds_are_the_known_values(self):
        self.assertEqual(self.data["solver"]["closed"]["expect"], {"round": 128, "jacobi": 99, "gs": 49, "sor": 18})
        self.assertEqual(self.data["solver"]["open"]["expect"], {"round": 45, "jacobi": 18, "gs": 10, "sor": 9})

    @unittest.skipUnless(shutil.which("node"), "Node.js is not installed")
    def test_browser_solvers_need_the_same_rounds(self):
        run = subprocess.run(["node", "-e", CHECK, str(ROOT / "demo" / "solvers.js")], input=json.dumps(self.data["solver"]),
                             capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(run.returncode, 0, run.stderr)
        for name, rounds in json.loads(run.stdout).items():
            with self.subTest(system=name):
                self.assertIsNone(rounds.pop("diverged"))
                self.assertEqual(rounds, self.data["solver"][name]["expect"])


if __name__ == "__main__":
    unittest.main()
