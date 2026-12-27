"""label_seed_web's page over every scored image: see the predicted score, correct it by hand.

Images are read in place from the manifest's source_abs paths. Your labels go
to --csv (uuid = manifest id, predicted_label = model score); seed.csv is only
read, to show labels you already gave. Binds to the Tailscale address only.

Usage:
  python scripts/label_scored_web.py \
      --manifest .../regressor/scoring/manifest.jsonl \
      --scores .../regressor/scoring/scores.csv \
      --csv .../regressor/scoring/labels.csv --port 8767
"""
import argparse
import csv
import json
import os
import ssl
import time
from urllib.parse import unquote, urlparse

import label_seed_web as base

SORT_MENU = """<label>order <select id=sort><option value=high>highest score first</option>
<option value=low>lowest score first</option><option value=random>random</option></select></label>
 <label><input type=checkbox id=skip checked>"""
SORT_JS = """function reorder(){
  const m=$('#sort').value;
  if(m==='random') for(let i=items.length-1;i>0;i--){const j=Math.random()*(i+1)|0;[items[i],items[j]]=[items[j],items[i]]}
  else items.sort((a,b)=>m==='high'?b.score-a.score:a.score-b.score);
  const first=items.findIndex(i=>i.label===null); idx=first>=0?first:0; show();
}
async function load(){"""


def page():
    html = base.HTML
    for old, new in [("<label><input type=checkbox id=skip checked>", SORT_MENU),
                     ("async function load(){", SORT_JS),
                     ("idx=first>=0?first:0; show();\n}\nfunction labeled",
                      "idx=first>=0?first:0; show();\n  $('#sort').onchange=e=>{reorder(); e.target.blur()};\n}\nfunction labeled"),
                     ("${it.uuid} ${it.source_rel||''}", "predicted=${it.score.toFixed(2)} ${it.source_rel||''}"),
                     ("Seed labeler</title>", "Score labeler</title>"),
                     ("<b>Seed labeler</b>", "<b>Score labeler</b>")]:
        assert old in html, f"label_seed_web's page changed: {old!r}"
        html = html.replace(old, new)
    return html


class Handler(base.Handler):
    def do_GET(self):
        path = urlparse(self.path).path
        if not path.startswith("/img/"):
            return super().do_GET()
        rec = self.server.records.get(os.path.splitext(unquote(path[5:]))[0])
        if rec is None or not os.path.isfile(rec["source_abs"]):
            return self._send(404, b"not found", "text/plain")
        with open(rec["source_abs"], "rb") as f:
            ctype = "image/png" if rec["source_abs"].lower().endswith(".png") else "image/jpeg"
            return self._send(200, f.read(), ctype, extra={"Cache-Control": "private, max-age=3600"})


class Server(base.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, addr, manifest, scores, csv_path):
        super().__init__(addr, Handler)
        self.records = {str(r["id"]): r for r in map(json.loads, open(manifest))}
        self.id_re = base.re.compile(r"^[\w.-]+$")
        self.csv_path = csv_path
        self.scored = [r for r in csv.DictReader(open(scores)) if r["score"]]
        self._labels = {}
        if os.path.exists(csv_path):
            with open(csv_path, newline="") as f:
                self._labels = {r["uuid"]: r for r in csv.DictReader(f)}

    def items(self):
        out = []
        for r in self.scored:
            mine = self._labels.get(r["id"], {}).get("label", r["label"])
            out.append({"uuid": r["id"], "score": float(r["score"]),
                        "label": float(mine) if mine not in (None, "") else None,
                        "prompt": self.records[r["id"]].get("prompt") or "",
                        "source_rel": r["source_rel"]})
        return out

    def save_label(self, uuid, label):
        score = next((r["score"] for r in self.scored if r["id"] == uuid), None)
        if score is None:
            return False
        self._labels[uuid] = {"uuid": uuid, "label": label, "timestamp": int(time.time()),
                              "predicted_label": score}
        tmp = self.csv_path + ".tmp"
        with open(tmp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["uuid", "label", "timestamp", "predicted_label"])
            w.writeheader()
            w.writerows(self._labels.values())
        os.replace(tmp, self.csv_path)
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--port", type=int, default=8767)
    args = ap.parse_args()

    ip = base.tailscale_ip()
    assert ip, "no Tailscale address; refusing to listen anywhere else"
    base.HTML = page()
    server = Server((ip, args.port), args.manifest, args.scores, args.csv)
    # Same self-signed cert as label_seed_web --https.
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain("/tmp/label_seed_web_cert.pem", "/tmp/label_seed_web_key.pem")
    server.socket = ctx.wrap_socket(server.socket, server_side=True)
    print(f"https://{ip}:{args.port}/  ({len(server.scored)} images) -> {args.csv}")
    server.serve_forever()


if __name__ == "__main__":
    main()
