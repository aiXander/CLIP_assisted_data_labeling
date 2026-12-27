"""Browser labeler for the seed set — writes to the same seed.csv as _3/label_seed.py.

Stdlib only. Serves the seed JPGs + a labeling page on --host:--port,
saves each score immediately (atomically) to <parent of seed_dir>/seed.csv
(columns: uuid,label,timestamp,predicted_label; 0-9 keys -> 0.0-0.9, '.' -> 1.0).

Usage:
  python scripts/label_seed_web.py \
      --seed_dir /home/rednax/12TBHDD/Datasets/set_01/regressor/seed --port 8765
Then open the printed LAN / Tailscale URL from the MacBook.
"""
import argparse
import csv
import json
import os
import re
import socket
import ssl
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, unquote

WRITE_LOCK = threading.Lock()

HTML = r"""<!doctype html><meta charset=utf-8>
<title>Seed labeler</title>
<style>
 body{margin:0;background:#111;color:#eee;font:15px system-ui,sans-serif;text-align:center}
 header{padding:8px 12px;display:flex;gap:16px;align-items:center;justify-content:space-between;flex-wrap:wrap}
 #bar{height:6px;background:#333} #bar>div{height:100%;background:#4caf50;width:0}
 img#pic{max-width:96vw;max-height:72vh;display:block;margin:8px auto;background:#000}
 #prompt{max-width:1100px;margin:6px auto;padding:0 12px;color:#ccc;text-align:left}
 details{max-width:1100px;margin:4px auto;text-align:left}
 details summary{cursor:pointer;color:#aaa;padding:0 12px}
 .keys{display:flex;gap:6px;justify-content:center;flex-wrap:wrap;padding:8px}
 button{background:#2a2a2a;color:#eee;border:1px solid #555;border-radius:6px;padding:10px 14px;font-size:16px;cursor:pointer}
 button:hover{background:#444} button.hot{background:#b71c1c}
 #status{color:#8f8;padding:4px;min-height:1.2em}
</style>
<header><b>Seed labeler</b><span id=meta></span>
 <label><input type=checkbox id=skip checked> skip labeled</label></header>
<div id=bar><div></div></div>
<img id=pic alt="">
<div class=keys id=keys></div>
<details><summary>prompt</summary><div id=prompt></div></details>
<div id=status></div>
<script>
const $=s=>document.querySelector(s);
let items=[], idx=0, busy=false;
async function load(){
  try{ items=await (await fetch('/api/items')).json(); }
  catch(e){ $('#status').textContent='server unreachable — retrying in 5s…'; setTimeout(load,5000); return; }
  if(!items.length){ $('#status').textContent='no images yet — generation in progress, refreshing…'; setTimeout(load,5000); return; }
  const first=items.findIndex(i=>i.label===null);
  idx=first>=0?first:0; show();
}
function labeled(){return items.filter(i=>i.label!==null).length}
function show(){
  const it=items[idx]; if(!it) return;
  $('#pic').src='/img/'+it.uuid+'.jpg';
  $('#prompt').textContent=it.prompt||'(no prompt)';
  $('#meta').textContent=`${idx+1}/${items.length} ${it.uuid} ${it.source_rel||''} prev=${it.label??'-'} labeled=${labeled()}`;
  document.querySelector('#bar>div').style.width=(100*labeled()/items.length)+'%';
  document.querySelectorAll('#keys button[data-k]').forEach(b=>{
    b.classList.toggle('hot', it.label!==null && Math.abs(it.label-parseFloat(b.dataset.k))<1e-9)});
}
async function score(v){
  if(busy) return; busy=true;
  const r=await fetch('/api/label',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({uuid:items[idx].uuid,label:v})});
  busy=false;
  if(!r.ok){$('#status').textContent='save failed: '+r.status; return}
  items[idx].label=v; $('#status').textContent='saved '+v; show();
  if($('#skip').checked){ // advance to next unlabeled
    for(let n=1;n<=items.length;n++){const j=(idx+n)%items.length;
      if(items[j].label===null){idx=j; show(); return}}
  }
}
function step(d){ idx=(idx+d+items.length)%items.length; show(); }
for(let k=0;k<=9;k++){
  const b=document.createElement('button'); b.textContent=k; b.dataset.k=k/10;
  b.onclick=()=>score(k/10); $('#keys').append(b);
}
const dot=document.createElement('button'); dot.textContent='1.0'; dot.dataset.k='1';
dot.onclick=()=>score(1); $('#keys').append(dot);
const prev=document.createElement('button'); prev.textContent='← Prev'; prev.onclick=()=>step(-1);
const next=document.createElement('button'); next.textContent='Next →'; next.onclick=()=>step(1);
$('#keys').append(prev,next);
addEventListener('keydown',e=>{
  if(/^[0-9]$/.test(e.key)) score(parseInt(e.key)/10);
  else if(e.key==='.'){e.preventDefault(); score(1);}
  else if(e.key==='ArrowRight'||e.key===' ') step(1);
  else if(e.key==='ArrowLeft') step(-1);
});
load();
</script>"""


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            return self._send(200, HTML.encode(), "text/html; charset=utf-8",
                              extra={"Cache-Control": "no-store"})
        if path == "/api/items":
            return self._send(200, json.dumps(self.server.items()).encode(),
                              "application/json",
                              extra={"Cache-Control": "no-store"})
        if path.startswith("/img/"):
            name = unquote(path[5:])
            base, ext = os.path.splitext(name)
            if self.server.id_re.match(base) and ext in (".jpg", ".png"):
                fp = os.path.join(self.server.seed_dir, name)
                if os.path.isfile(fp):
                    with open(fp, "rb") as f:
                        return self._send(200, f.read(),
                                          "image/jpeg" if ext == ".jpg" else "image/png",
                                          extra={"Cache-Control": "private, max-age=3600"})
            return self._send(404, b"not found", "text/plain")
        return self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if urlparse(self.path).path != "/api/label":
            return self._send(404, b"not found", "text/plain")
        try:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            uuid, label = body["uuid"], float(body["label"])
            assert self.server.id_re.match(uuid) and 0.0 <= label <= 1.0
        except Exception:
            return self._send(400, b"bad label", "text/plain")
        with WRITE_LOCK:
            ok = self.server.save_label(uuid, label)
        return self._send(200 if ok else 404, b"ok" if ok else b"unknown uuid",
                          "text/plain")

    def _send(self, code, data, ctype, extra=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, addr, seed_dir, csv_path, id_pattern, prompts_path):
        super().__init__(addr, Handler)
        self.seed_dir, self.csv_path = seed_dir, csv_path
        self.id_re = re.compile(id_pattern)
        self._labels = {}  # uuid -> row dict
        self._prompts = {}
        if prompts_path and os.path.exists(prompts_path):
            for line in open(prompts_path):
                rec = json.loads(line)
                self._prompts[rec["uuid"]] = rec
        if os.path.exists(csv_path):
            with open(csv_path, newline="") as f:
                for r in csv.DictReader(f):
                    self._labels[r["uuid"]] = r

    def _meta(self, uuid):
        if uuid in self._prompts:
            return self._prompts[uuid]
        # Fallback: per-file sidecar JSON (e.g. generation outputs).
        for ext in (".png", ".jpg"):
            sidecar = os.path.join(self.seed_dir, uuid + ".json")
            if os.path.isfile(sidecar):
                try:
                    return json.load(open(sidecar))
                except Exception:
                    return {}
        return {}

    def items(self):
        out = []
        for name in sorted(os.listdir(self.seed_dir)):
            base, ext = os.path.splitext(name)
            if not self.id_re.match(base) or ext not in (".jpg", ".png"):
                continue
            row = self._labels.get(base, {})
            try:
                label = float(row["label"]) if row.get("label") not in (None, "") else None
            except ValueError:
                label = None
            meta = self._meta(base)
            out.append({"uuid": base, "label": label,
                        "prompt": meta.get("prompt", ""),
                        "source_rel": meta.get("source_rel", meta.get("tag", ""))})
        return out

    def save_label(self, uuid, label):
        if not (os.path.isfile(os.path.join(self.seed_dir, uuid + ".jpg"))
                or os.path.isfile(os.path.join(self.seed_dir, uuid + ".png"))):
            return False
        row = self._labels.setdefault(uuid, {"uuid": uuid, "label": "",
                                             "timestamp": "", "predicted_label": ""})
        row.update({"uuid": uuid, "label": label,
                    "timestamp": int(time.time())})
        fields = ["uuid", "label", "timestamp", "predicted_label"]
        tmp = self.csv_path + ".tmp"
        with open(tmp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for u in sorted(self._labels):
                w.writerow({k: self._labels[u].get(k, "") for k in fields})
        os.replace(tmp, self.csv_path)
        return True


def lan_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return None


def tailscale_ip():
    try:
        return subprocess.check_output(["tailscale", "ip", "-4"],
                                       text=True, timeout=5).strip()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed_dir", default="/home/rednax/12TBHDD/Datasets/set_01/regressor/seed")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--csv", default=None,
                    help="Label CSV (default: <parent of seed_dir>/<basename>.csv)")
    ap.add_argument("--id_pattern", default=r"^seed_\d{4}$",
                    help="Regex for image ids (basenames without extension)")
    ap.add_argument("--https", action="store_true",
                    help="Serve HTTPS with a self-signed cert (browsers upgrading http->https will land here)")
    args = ap.parse_args()

    csv_path = args.csv or os.path.join(
        os.path.dirname(args.seed_dir.rstrip("/")),
        os.path.basename(args.seed_dir.rstrip("/")) + ".csv")
    prompts_path = os.path.join(args.seed_dir, "prompts.jsonl")
    server = Server((args.host, args.port), args.seed_dir, csv_path,
                    args.id_pattern, prompts_path)
    scheme = "http"
    if args.https:
        cert, key = "/tmp/label_seed_web_cert.pem", "/tmp/label_seed_web_key.pem"
        if not os.path.exists(cert):
            subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048",
                            "-keyout", key, "-out", cert, "-days", "3650", "-nodes",
                            "-subj", "/CN=label-seed-web",
                            "-addext", "subjectAltName=IP:127.0.0.1,IP:192.168.0.202,IP:100.117.34.17"],
                           check=True, capture_output=True)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(cert, key)
        server.socket = ctx.wrap_socket(server.socket, server_side=True)
        scheme = "https"
    for ip in {lan_ip(), tailscale_ip()}:
        if ip:
            print(f"{scheme}://{ip}:{args.port}/")
    print(f"serving {args.seed_dir} -> labels in {csv_path}")
    server.serve_forever()


if __name__ == "__main__":
    main()
