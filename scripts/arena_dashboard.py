import argparse
import csv
import json
import math
import statistics
import webbrowser

from http.server import (
    BaseHTTPRequestHandler,
    ThreadingHTTPServer,
)
from pathlib import Path


def read_csv(path):
    try:
        with path.open(newline="") as f:
            return list(csv.DictReader(f))
    except FileNotFoundError:
        return []


def percentile(values, q):
    if not values:
        return None
    values = sorted(values)
    index = max(
        0, math.ceil(q * len(values)) - 1
    )
    return values[index]


def telemetry(root):

    decisions = read_csv(
        root / "decisions.csv"
    )

    players = {}

    for row in decisions:
        try:
            pid = int(row["player"])
            rate = int(row["rate"])
            elapsed = float(row["decision_ms"])
            fallback = int(row["fallback"])
        except (ValueError, TypeError, KeyError):
            continue

        p = players.setdefault(pid, {
            "policy": row["policy"],
            "rate": rate,
            "decisions": 0,
            "fallbacks": 0,
            "latencies": [],
            "rates": [],
            "ages": {},
        })

        p["rate"] = rate
        p["decisions"] += 1
        p["fallbacks"] += fallback
        p["latencies"].append(elapsed)
        p["rates"].append(rate)

    for path in root.glob("client*.csv"):

        for row in read_csv(path):

            try:
                observer = int(row["observer"])
                entity = int(row["player"])
                tick = int(row["sample_tick"])
                age = float(row["aoi_ms"])
            except (ValueError, TypeError, KeyError):
                continue

            if observer == entity or tick < 450:
                continue

            if observer not in players:
                continue

            players[observer]["ages"][tick] = age

    output = []

    for pid, p in sorted(players.items()):

        samples = sorted(p["ages"].items())
        ages = [age for _, age in samples]

        output.append({
            "player": pid,
            "policy": p["policy"],
            "rate": p["rate"],
            "mean_aoi": (
                statistics.mean(ages)
                if ages else None
            ),
            "p95_aoi": percentile(ages, .95),
            "current_aoi": (
                ages[-1] if ages else None
            ),
            "estimated_kbps": (
                statistics.mean(p["rates"])
                * 284 * 8 / 1000
            ),
            "decision_p95": percentile(
                p["latencies"], .95
            ),
            "fallbacks": p["fallbacks"],
            "decisions": p["decisions"],
            "samples": len(ages),
            "history": [
                [tick / 180, age]
                for tick, age in samples[-200:]
            ],
        })

    return {
        "experiment": root.name,
        "complete": (
            root / "server.json"
        ).exists(),
        "players": output,
    }


HTML = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport"
      content="width=device-width,initial-scale=1">
<title>PULSE / Network Observatory</title>
<style>
* { box-sizing: border-box; }
body {
  margin: 0; padding: 40px;
  background: #0a0e13; color: #e1e8ef;
  font-family: ui-monospace, Menlo, monospace;
}
header {
  display:flex; justify-content:space-between;
  align-items:center; border-bottom:1px solid #29343e;
  padding-bottom:22px; margin-bottom:30px;
}
h1 { font-size:25px; letter-spacing:-1px; }
h2 { font-size:15px; font-weight:500; }
small, label { color:#82909f; }
#status { color:#6ee7b7; }
#players {
  display:grid; gap:16px;
  grid-template-columns:repeat(auto-fit,minmax(280px,1fr));
}
.panel {
  padding:24px; background:#10171f;
  border:1px solid #29343e;
}
.metrics {
  display:grid; grid-template-columns:1fr 1fr;
  gap:20px; margin-top:24px;
}
.metric strong {
  display:block; margin-top:8px;
  font-size:24px; font-weight:500;
}
.rate { font-size:44px; margin:24px 0 5px; }
canvas { width:100%; height:260px; display:block; }
.legend { margin:16px 0; font-size:12px; }
footer { margin-top:24px; color:#82909f; font-size:12px; }
@media(max-width:600px) { body { padding:16px; } }
</style>
</head>
<body>
<header>
  <div>
    <small>PULSE / NETCODE LAB</small>
    <h1>NETWORK OBSERVATORY</h1>
    <small id="experiment">Connecting...</small>
  </div>
  <small id="status">CONNECTING</small>
</header>

<div id="players"></div>

<section class="panel" style="margin-top:20px">
  <h2>INFORMATION FRESHNESS / RECENT SAMPLES</h2>
  <div id="legend" class="legend"></div>
  <canvas id="chart"></canvas>
</section>

<footer>
  UDP LOOPBACK · SYNTHETIC NETWORK IMPAIRMENT
  · BANDWIDTH ESTIMATED FROM SCHEDULED RATES
</footer>

<script>
const colors = ["#94a3b8","#2dd4bf","#fbbf24","#818cf8"];

const fmt = (v,d=1) =>
  v == null ? "--" : Number(v).toFixed(d);

function escapeHTML(value) {
  return String(value).replace(/[&<>"']/g,
    c => ({
      "&":"&amp;", "<":"&lt;", ">":"&gt;",
      '"':"&quot;", "'":"&#39;"
    })[c]);
}

function metric(label,value) {
  return `<div class="metric">
    <label>${label}</label>
    <strong>${value}</strong>
  </div>`;
}

function draw(players) {
  const canvas = document.getElementById("chart");
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  const dpr = window.devicePixelRatio || 1;

  canvas.width = w*dpr;
  canvas.height = h*dpr;

  const c = canvas.getContext("2d");
  c.scale(dpr,dpr);

  const points = players.flatMap(p=>p.history);

  if (!points.length) return;

  const start = Math.min(...points.map(p=>p[0]));
  const end = Math.max(...points.map(p=>p[0]));
  const max = Math.max(250,...points.map(p=>p[1]));

  const x = t => 55+(t-start)/Math.max(1,end-start)*(w-70);
  const y = a => h-25-a/max*(h-45);

  c.font = "11px monospace";

  for(let i=0;i<=4;i++) {
    const v = max*i/4;

    c.strokeStyle="#25303a";
    c.beginPath();
    c.moveTo(55,y(v));
    c.lineTo(w-15,y(v));
    c.stroke();

    c.fillStyle="#82909f";
    c.fillText(v.toFixed(0)+"ms",0,y(v)+4);
  }

  c.fillStyle="#82909f";
  c.fillText(start.toFixed(1)+"s",55,h-5);
  c.fillText(end.toFixed(1)+"s",w-55,h-5);

  players.forEach((p,i)=>{
    c.beginPath();
    c.strokeStyle=colors[i%colors.length];
    c.lineWidth=1.8;

    p.history.forEach(([t,a],j)=>{
      if(j===0)c.moveTo(x(t),y(a));
      else c.lineTo(x(t),y(a));
    });

    c.stroke();
  });
}

async function update() {
  try {
    const response = await fetch("/api",{
      cache:"no-store"
    });
    const data = await response.json();

    document.getElementById("experiment").textContent =
      data.experiment;

    document.getElementById("status").textContent =
      data.complete ? "COMPLETE" : "LIVE / WAITING FOR DATA";

    document.getElementById("players").innerHTML =
      data.players.map((p,i)=>`
        <section class="panel">
          <small>CLIENT 0${p.player}</small>
          <h2>${escapeHTML(p.policy.toUpperCase())}</h2>

          <div class="rate"
               style="color:${colors[i%colors.length]}">
            ${p.rate} Hz
          </div>

          <small>CURRENT SNAPSHOT RATE</small>

          <div class="metrics">
            ${metric("CURRENT AoI",fmt(p.current_aoi)+" ms")}
            ${metric("MEAN AoI",fmt(p.mean_aoi)+" ms")}
            ${metric("P95 AoI",fmt(p.p95_aoi)+" ms")}
            ${metric("EST. BANDWIDTH",fmt(p.estimated_kbps)+" kbps")}
            ${metric("DECISION P95",fmt(p.decision_p95,3)+" ms")}
            ${metric("FALLBACKS",p.fallbacks+"/"+p.decisions)}
          </div>
        </section>
      `).join("");

    document.getElementById("legend").innerHTML =
      data.players.map((p,i)=>
        `<span style="color:${colors[i%colors.length]}">
          ● ${escapeHTML(p.policy)}
        </span>`
      ).join(" &nbsp;&nbsp; ");

    draw(data.players);

  } catch(e) {
    document.getElementById("status").textContent =
      "TELEMETRY UNAVAILABLE";
  }

  setTimeout(update,1000);
}

update();
</script>
</body>
</html>
"""


def main():

    p = argparse.ArgumentParser()

    p.add_argument("--root", type=Path)
    p.add_argument("--port", type=int, default=8765)

    a = p.parse_args()

    root = a.root

    if root is None:
        base = Path("benchmarks/stage6c")

        candidates = [
            path for path in base.iterdir()
            if path.is_dir()
            and (path/"server.log").exists()
        ]

        if not candidates:
            raise RuntimeError(
                "Launch an arena experiment first"
            )

        root = max(
            candidates,
            key=lambda x: (x/"server.log").stat().st_mtime
        )

    class Handler(BaseHTTPRequestHandler):

        def do_GET(self):

            if self.path == "/api":
                body = json.dumps(
                    telemetry(root),
                    allow_nan=False
                ).encode()

                mime = "application/json"

            elif self.path == "/":
                body = HTML.encode()
                mime = "text/html; charset=utf-8"

            else:
                self.send_error(404)
                return

            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    url = f"http://127.0.0.1:{a.port}"

    with ThreadingHTTPServer(
        ("127.0.0.1", a.port), Handler
    ) as server:

        print("PULSE NETWORK OBSERVATORY")
        print("Experiment:", root)
        print("Dashboard:", url)

        webbrowser.open(url)

        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
