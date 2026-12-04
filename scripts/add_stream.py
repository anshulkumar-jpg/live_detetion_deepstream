"""Interactive: add live streams by address and choose which model runs on each.

    python scripts/add_stream.py                  # asks for the stream address(es), then the model
    python scripts/add_stream.py URL [URL ...]    # same, with the address(es) given directly
    add_stream.bat                                # same, double-click on Windows

Accepted stream types (the type is detected from the address, nothing else is asked):
    rtsp://admin:password@192.168.1.100:554/stream1      RTSP
    rtmp://192.168.1.50/live/camera1                     RTMP
    http://192.168.1.50:8888/camera1/index.m3u8          HLS
    http://192.168.1.50:8889/camera1/                    MediaMTX page (its RTSP/HLS stream is found automatically)
    http://192.168.1.100/video                           HTTP / MJPEG
A password inside the address is sent only to your own API (stored encrypted there, never shown again).
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

import httpx

try:
    from scripts._tls import tls_verify
except ImportError:  # run as "python scripts/x.py"
    from _tls import tls_verify

ROOT = Path(__file__).resolve().parent.parent
G, Y, R, C, D, B, X = "\033[32m", "\033[33m", "\033[31m", "\033[36m", "\033[2m", "\033[1m", "\033[0m"
if os.name == "nt":
    os.system("")

# Menu: key -> (title, description, [(model_id, parent_model_id or None)], cascade?)
MODELS = {
    "1": ("Person detection", "finds every person (YOLO26s)", [("person_detection", None)], False),
    "2": ("Vehicle detection", "car, motorcycle, bus, truck", [("vehicle_detection", None)], False),
    "3": ("Person + posture", "person boxes labelled STANDING / SITTING / FALLEN (fall alert)",
          [("person_detection", None), ("fall_detection", "person_detection")], True),
    "4": ("Fall detection only", "raw fall model on the full frame (weak, not recommended)", [("fall_detection", None)], False),
}


# Detection frequency. Tracking ALWAYS runs on every frame; this only controls how often the detector runs.
# key -> (frames skipped between detections, title, description)
INTERVALS = {
    "1": (0, "Every frame", "most accurate, heaviest on the GPU"),
    "2": (1, "Skip 1 frame", "detect on every 2nd frame"),
    "3": (2, "Skip 2 frames", "detect on every 3rd frame"),
    "4": (3, "Skip 3 frames", "detect on every 4th frame"),
    "5": (4, "Skip 4 frames", "detect on every 5th frame, lightest"),
}


# Tracking algorithm. key -> (tracker_type for the API, title, description, runs in python?)
TRACKERS = {
    "1": ("NvDCF", "NvDCF", "DeepStream GPU tracker, follows objects by appearance even when detection is skipped (default)", False),
    "2": ("NvSORT", "SORT", "fast and simple, motion only", False),
    "3": ("IOU", "IOU", "simplest and lightest", False),
    "4": ("NvDeepSORT", "DeepSORT", "uses appearance, needs a Re-ID model on the camera", False),
    "5": ("ByteTrack", "ByteTrack", "great for crowds, keeps low-confidence boxes alive", True),
    "6": ("OCSORT", "OC-SORT", "best through occlusion and crossing paths", True),
    "7": ("BoTSORT", "BoT-SORT", "ByteTrack style + appearance when a Re-ID model is available", True),
    "8": ("StrongSORT", "StrongSORT", "DeepSORT style + appearance when a Re-ID model is available", True),
}


PY_TRACKERS = {v[0] for v in TRACKERS.values() if v[3]}


def load_env() -> dict[str, str]:
    env: dict[str, str] = {}
    f = ROOT / ".env"
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
    return env


def ask(prompt: str, default: str | None = None, validate=None) -> str:
    while True:
        suffix = f" [{default}]" if default else ""
        v = input(f"{B}{prompt}{X}{suffix}: ").strip() or (default or "")
        if not v:
            print(f"  {R}Please enter a value.{X}")
            continue
        if validate:
            err = validate(v)
            if err:
                print(f"  {R}{err}{X}")
                continue
        return v


def valid_stream(v: str) -> str | None:
    if not re.match(r"^(rtsp|rtsps|rtmp|rtmps|http|https)://[^\s]+$", v, re.I):
        return "Stream must start with rtsp://, rtmp://, http:// or https:// (RTSP, RTMP, HLS .m3u8, MJPEG)."
    return None


def mask(url: str) -> str:
    """Hide the password when a URL is printed."""
    return re.sub(r"(://[^:/@\s]+):[^@/\s]*@", r"\1:****@", url)


def probe(url: str, timeout_s: int = 8) -> tuple[str | None, str]:
    """Open one stream (any type). Returns (info, reason): info is 'codec WxH' on success; reason is
    ok | auth | forbidden | notfound | network | nodata | other | noffprobe."""
    exe = shutil.which("ffprobe")
    if not exe:
        return None, "noffprobe"
    cmd = [exe, "-v", "error"]
    if url.lower().startswith("rtsp"):
        cmd += ["-rtsp_transport", "tcp", "-timeout", str(timeout_s * 1_000_000)]
    else:  # RTMP / HTTP
        cmd += ["-rw_timeout", str(timeout_s * 1_000_000)]
    cmd += ["-select_streams", "v:0", "-show_entries", "stream=codec_name,width,height", "-of", "csv=p=0", url]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s + 8)
    except subprocess.TimeoutExpired:
        return None, "network"
    out = r.stdout.strip().splitlines()
    if r.returncode == 0 and out and out[0].count(",") == 2:
        codec, w, h = out[0].split(",")
        return f"{codec} {w}x{h}", "ok"
    err = (r.stderr or "").lower()
    if "401" in err or "unauthorized" in err:
        return None, "auth"
    if "403" in err or "forbidden" in err:
        return None, "forbidden"
    if "404" in err or "not found" in err:
        return None, "notfound"
    if any(t in err for t in ("refused", "timed out", "timeout", "no route", "unreachable", "network")):
        return None, "network"
    if "invalid data" in err:
        return None, "nodata"
    return None, "other"


def candidates(url: str) -> list[str]:
    """Addresses to try for one input. A MediaMTX web page (port 8889 = WebRTC page, 8888 = HLS page, no file in the path)
    is not a video itself, so its real RTSP and HLS streams are tried first."""
    u = urlsplit(url)
    if u.scheme.lower() in ("http", "https") and u.port in (8888, 8889) and not u.path.lower().endswith((".m3u8", ".mjpg", ".mjpeg")):
        path = u.path.strip("/")
        auth = f"{u.username}:{u.password}@" if u.username and u.password else (f"{u.username}@" if u.username else "")
        host = u.hostname or ""
        return [f"rtsp://{auth}{host}:8554/{path}", f"{u.scheme}://{auth}{host}:8888/{path}/index.m3u8", url]
    return [url]


def explain(why: str) -> str:
    return {"auth": "login rejected (401) - put user:password in the address",
            "forbidden": "access denied (403)",
            "notfound": "stream path not found (404)",
            "network": "cannot connect - check the address, port and network",
            "nodata": "connected, but no video data",
            "noffprobe": "ffprobe is not installed, so the stream was not checked (winget install Gyan.FFmpeg)"}.get(why, "could not open the stream")


def stream_id(url: str) -> str:
    u = urlsplit(url)
    return "STR_" + re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{u.hostname or 'stream'}{u.path}").strip("_")[:50]


def read_streams() -> list[str]:
    print(f"\n{B}Paste the stream address(es){X}, one per line. Press Enter on an empty line when done.")
    print(f"{D}  rtsp://admin:password@192.168.1.100:554/stream1{X}")
    print(f"{D}  rtmp://192.168.1.50/live/camera1{X}")
    print(f"{D}  http://192.168.1.50:8888/camera1/index.m3u8   (HLS){X}")
    print(f"{D}  http://192.168.1.50:8889/camera1/             (MediaMTX page){X}")
    print(f"{D}  http://192.168.1.100/video                    (HTTP / MJPEG){X}")
    out: list[str] = []
    while True:
        v = input(f"{B}Stream {len(out) + 1}{X}: ").strip()
        if not v:
            if out:
                return out
            print(f"  {R}Please enter at least one stream address.{X}")
            continue
        err = valid_stream(v)
        if err:
            print(f"  {R}{err}{X}")
            continue
        out.append(v)


def check_stream(url: str) -> str | None:
    """Find the address that really plays. Returns it, or None if the user gives up on this stream."""
    why = "other"
    for cand in candidates(url):
        info, why = probe(cand)
        if info:
            print(f"  {G}OK{X}  {mask(cand)}  {D}{info}{X}")
            return cand
        if why == "noffprobe":
            print(f"  {Y}{explain(why)}{X}")
            return url
        print(f"  {D}no  {mask(cand)}  ({explain(why)}){X}")
    print(f"  {Y}Could not open it: {explain(why)}.{X}")
    return url if input("  Add it anyway? [y/N]: ").strip().lower() == "y" else None


def parse_selection(text: str, available: list[int]) -> list[int]:
    text = text.strip().lower()
    if text in ("", "all", "a"):
        return available
    chosen: set[int] = set()
    for part in text.replace(" ", "").split(","):
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        if not m:
            raise ValueError(f"cannot understand '{part}'")
        lo, hi = int(m.group(1)), int(m.group(2) or m.group(1))
        chosen.update(range(lo, hi + 1))
    bad = sorted(chosen - set(available))
    if bad:
        raise ValueError(f"channel(s) {bad} are not live")
    return sorted(chosen)


def model_classes(api, model_id: str) -> list[tuple[int, str]]:
    """Classes of a model that a camera may choose from (those the model does not already filter out)."""
    r = api.call("GET", f"/models/{model_id}")
    v = (r.json().get("active_version") or {}) if r.status_code == 200 else {}
    props, labels = v.get("nvinfer_properties") or {}, v.get("labels") or []
    n = int(props.get("num-detected-classes") or len(labels) or 0)
    raw = props.get("filter-out-class-ids")
    out = {int(x) for x in str(raw).replace(",", ";").split(";") if x.strip()} if raw not in (None, "") else set()
    return [(i, labels[i] if i < len(labels) else str(i)) for i in range(n) if i not in out]


def model_defaults(api, model_id: str) -> tuple[float, float]:
    """The model's registered confidence and NMS IoU (what is used when the camera sets nothing)."""
    r = api.call("GET", f"/models/{model_id}")
    v = (r.json().get("active_version") or {}) if r.status_code == 200 else {}
    a = (v.get("class_attrs") or {}).get("all", {})
    return float(a.get("pre-cluster-threshold", 0.25)), float(a.get("nms-iou-threshold", 0.45))


def ask_float(prompt: str, default: float, lo: float, hi: float) -> float:
    while True:
        text = input(f"{B}{prompt}{X} [{lo:g}-{hi:g}] (Enter = {default:g}): ").strip()
        if not text:
            return default
        try:
            v = float(text)
            if lo <= v <= hi:
                return round(v, 3)
        except ValueError:
            pass
        print(f"  {R}Enter a number between {lo:g} and {hi:g}, for example {default:g}.{X}")


def class_menu(title: str, classes: list[tuple[int, str]]) -> list[int] | None:
    """Ask which classes to use. Returns the chosen class ids, or None for 'all'."""
    names = ", ".join(n for _, n in classes)
    print(f"\n{B}{title}{X}")
    print(f"  {C}1{X}) All of them  {D}({names}){X}")
    print(f"  {C}2{X}) Only some of them")
    if ask("Choose", "1", lambda v: None if v in ("1", "2") else "Type 1 or 2.") == "1":
        return None
    print("  " + "    ".join(f"{C}{k}{X}) {n}" for k, (_, n) in enumerate(classes, 1)))
    while True:
        text = input(f"{B}Enter the numbers you want{X} (for example 1,3): ").strip()
        try:
            picked = [n for n in parse_selection(text, list(range(1, len(classes) + 1)))]
            if text and picked:
                ids = [classes[n - 1][0] for n in picked]
                return None if len(ids) == len(classes) else ids
        except ValueError:
            pass
        print(f"  {R}Type numbers from the list above, like 1,3 or 2-3.{X}")


def model_menu(title: str) -> str:
    print(f"\n{B}{title}{X}")
    for k, (name, desc, *_rest) in MODELS.items():
        print(f"  {C}{k}{X}) {name:<20} {D}{desc}{X}")
    while True:
        v = input(f"{B}Choose model [1-{len(MODELS)}]{X}: ").strip()
        if v in MODELS:
            return v
        print(f"  {R}Type a number from the list.{X}")


def tracker_menu(title: str) -> str:
    print(f"\n{B}{title}{X}")
    for k, (_, name, desc, py) in TRACKERS.items():
        tag = f"{Y}python{X}" if py else f"{G}GPU{X}   "
        print(f"  {C}{k}{X}) {name:<11} [{tag}] {D}{desc}{X}")
    print(f"{D}[python] trackers run in the worker and need detection on every frame (the detection-frequency question is skipped).{X}")
    while True:
        v = input(f"{B}Choose tracker [1-{len(TRACKERS)}]{X} (Enter = 1): ").strip() or "1"
        if v in TRACKERS:
            return TRACKERS[v][0]
        print(f"  {R}Type a number from the list.{X}")


def interval_menu(title: str) -> int:
    print(f"\n{B}{title}{X}")
    print(f"{D}Tracking (person IDs) always runs on every frame. This chooses how often the detector runs.{X}")
    for k, (_, name, desc) in INTERVALS.items():
        print(f"  {C}{k}{X}) {name:<14} {D}{desc}{X}")
    while True:
        v = input(f"{B}Choose [1-{len(INTERVALS)}]{X} (Enter = 1): ").strip() or "1"
        if v in INTERVALS:
            return INTERVALS[v][0]
        print(f"  {R}Type a number from the list.{X}")


class Api:
    def __init__(self, base: str, user: str, password: str) -> None:
        self.base, self.http = base, httpx.Client(verify=tls_verify(), timeout=30)
        r = self.http.post(f"{base}/api/v1/auth/token", json={"username": user, "password": password})
        r.raise_for_status()
        self.h = {"Authorization": f"Bearer {r.json()['access_token']}"}

    def call(self, method: str, path: str, **kw) -> httpx.Response:
        return self.http.request(method, f"{self.base}/api/v1{path}", headers=self.h, **kw)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="https://localhost:8443")
    ap.add_argument("urls", nargs="*", help="stream address(es); asked if not given")
    a = ap.parse_args()

    env = load_env()
    admin_pw = os.environ.get("VMS_PASSWORD") or env.get("BOOTSTRAP_ADMIN_PASSWORD", "")
    try:
        api = Api(a.api, env.get("BOOTSTRAP_ADMIN_USERNAME", "admin"), admin_pw)
    except Exception:
        sys.exit(f"{R}Cannot reach the VMS API at {a.api}. Start the system first (run_all.bat), then try again.{X}")

    print(f"\n{B}=== Add stream ==={X}")
    wanted = a.urls or read_streams()
    for u in wanted:
        if valid_stream(u):
            sys.exit(f"{R}{valid_stream(u)}{X}  ({mask(u)})")

    print(f"\n{C}Checking the stream(s)...{X}")
    existing = {c["id"] for c in (api.call("GET", "/streams", params={"limit": 1000}).json() or {}).get("items", [])}
    urls: dict[int, str] = {}
    cid_of: dict[int, str] = {}
    for url in wanted:
        print(f"\n{mask(url)}")
        good = check_stream(url)
        if not good:
            continue
        base, cid, n = stream_id(good), stream_id(good), 2
        while cid in cid_of.values():  # two different addresses that look alike in this batch
            cid, n = f"{base}_{n}", n + 1
        urls[len(urls) + 1] = good
        cid_of[len(cid_of) + 1] = cid
    if not urls:
        print("No stream to add. Cancelled.")
        return 1
    picked = sorted(urls)
    for ch in picked:
        if cid_of[ch] in existing:
            print(f"{Y}{cid_of[ch]} is already added - its models/settings will be updated.{X}")

    mode = "1"
    if len(picked) > 1:
        print(f"\n{B}Model for these {len(picked)} cameras:{X}")
        print(f"  {C}1{X}) Same model on all of them")
        print(f"  {C}2{X}) Choose a model for each camera")
        mode = ask("Choose", "1", lambda v: None if v in ("1", "2") else "Type 1 or 2.")
    plan: dict[int, str] = {}
    if mode == "1":
        key = model_menu("Which model should run on your camera(s)?")
        plan = {ch: key for ch in picked}
    else:
        for ch in picked:
            plan[ch] = model_menu(f"Model for channel {ch}")

    trk: dict[int, str] = {}
    if len(picked) > 1 and ask("\nUse the same tracker for all cameras? (y/n)", "y",
                               lambda v: None if v.lower() in ("y", "n") else "Type y or n.").lower() == "n":
        for ch in picked:
            trk[ch] = tracker_menu(f"Tracker for channel {ch}")
    else:
        one = tracker_menu("Which tracking algorithm should run on your camera(s)?")
        trk = {ch: one for ch in picked}

    skip: dict[int, int] = {}
    native = [ch for ch in picked if trk[ch] not in PY_TRACKERS]
    if not native:
        skip = {ch: 0 for ch in picked}
    elif len(native) > 1 and ask("\nUse the same detection frequency for all cameras? (y/n)", "y",
                               lambda v: None if v.lower() in ("y", "n") else "Type y or n.").lower() == "n":
        skip = {ch: 0 for ch in picked}
        for ch in native:
            skip[ch] = interval_menu(f"Detection frequency for channel {ch}")
    else:
        every = interval_menu("How often should detection run?")
        skip = {ch: (every if ch in native else 0) for ch in picked}

    # check models exist in the system
    have = {m["id"] for m in api.call("GET", "/models").json()}
    for ch, key in plan.items():
        missing = [m for m, _ in MODELS[key][2] if m not in have]
        if missing:
            sys.exit(f"{R}Model(s) {missing} are not registered. Run run_all.bat first.{X}")

    # which classes of each model should be detected (asked only when a model offers more than one class)
    info = {m: model_classes(api, m) for key in set(plan.values()) for m, _ in MODELS[key][2]}
    det: dict[int, dict[str, list[int] | None]] = {ch: {} for ch in picked}

    def ask_for(key: str, who: str) -> dict[str, list[int] | None]:
        out: dict[str, list[int] | None] = {}
        for m, parent in MODELS[key][2]:
            classes = info[m]
            if len(classes) < 2:
                continue
            title = (f"Which postures should be highlighted on each person{who}?" if parent
                     else f"Which classes should {m.replace('_', ' ')} detect{who}?")
            out[m] = class_menu(title, classes)
        return out

    if mode == "1":
        shared = ask_for(plan[picked[0]], "")
        for ch in picked:
            det[ch] = dict(shared)
    else:
        for ch in picked:
            det[ch] = ask_for(plan[ch], f" on channel {ch}")

    defaults = {m: model_defaults(api, m) for m in info}
    sens: dict[int, dict[str, tuple[float, float | None]]] = {ch: {} for ch in picked}

    def ask_sens(key: str, who: str) -> dict[str, tuple[float, float | None]]:
        items_ = MODELS[key][2]
        shown = ", ".join(f"{m.replace('_detection', '')} conf {defaults[m][0]:g}" + ("" if p else f" / IoU {defaults[m][1]:g}")
                          for m, p in items_)
        print(f"\n{B}Detection sensitivity{who}{X}")
        print(f"{D}Confidence = how sure the model must be before a box is shown. Lower finds more, with more false alarms.{X}")
        print(f"{D}IoU = how much two boxes may overlap before they count as one object. Lower merges more, higher keeps crowds apart.{X}")
        print(f"  {C}1{X}) Recommended settings  {D}({shown}){X}")
        print(f"  {C}2{X}) Set my own confidence and IoU")
        if ask("Choose", "1", lambda v: None if v in ("1", "2") else "Type 1 or 2.") == "1":
            return {}
        out_: dict[str, tuple[float, float | None]] = {}
        for m, parent in items_:
            name = m.replace("_", " ")
            if parent:
                conf = ask_float(f"Confidence for {name} (how sure before a posture label is shown)", defaults[m][0], 0.01, 0.99)
                out_[m] = (conf, None)
            else:
                conf = ask_float(f"Confidence for {name}", defaults[m][0], 0.01, 0.99)
                iou = ask_float(f"IoU (NMS overlap) for {name}", defaults[m][1], 0.05, 0.95)
                out_[m] = (conf, iou)
        return out_

    if mode == "1":
        shared_s = ask_sens(plan[picked[0]], "")
        for ch in picked:
            sens[ch] = dict(shared_s)
    else:
        for ch in picked:
            sens[ch] = ask_sens(plan[ch], f" on channel {ch}")

    def names_of(model_id: str, ids: list[int] | None) -> str:
        names = dict(info[model_id])
        return "all" if ids is None else ",".join(names.get(i, str(i)) for i in ids)

    print(f"\n{B}Summary{X}")
    for ch in picked:
        n = skip[ch]
        tname = next(v[1] for v in TRACKERS.values() if v[0] == trk[ch])
        print(f"  {cid_of[ch]}  ->  {MODELS[plan[ch]][0]}, detection "
              + ("every frame" if n == 0 else f"every {n + 1}th frame (skip {n})").replace("1th", "1st")
              + f", tracker {tname}")
        for m, ids in det[ch].items():
            print(f"      {D}{m.replace('_', ' ')} classes:{X} {names_of(m, ids)}")
        for m, (c_, i_) in sens[ch].items():
            print(f"      {D}{m.replace('_', ' ')} sensitivity:{X} confidence {c_:g}" + (f", IoU {i_:g}" if i_ is not None else ""))
    if input(f"\n{B}Add and start these streams? [Y/n]{X}: ").strip().lower() == "n":
        print("Cancelled.")
        return 0

    for ch in picked:
        cid = cid_of[ch]
        _, _, items, cascade = MODELS[plan[ch]]
        body = {"id": cid, "name": mask(urls[ch])[:120], "stream_mode": "annotated", "stream_url": urls[ch]}
        r = api.call("POST", "/streams", json=body)
        if r.status_code == 409:
            print(f"  {Y}{cid} already exists - its address and models are being updated{X}")
            api.call("PUT", f"/streams/{cid}", json={"stream_url": urls[ch]})
        elif r.status_code >= 300:
            print(f"  {R}{cid}: could not add ({r.status_code}) {r.text[:150]}{X}")
            continue
        req = {"models": [{"model_id": m, **({"parent_model_id": p, "operate_on_class_ids": [0]} if p else {}),
                           **({"detect_class_ids": det[ch][m]} if det[ch].get(m) else {}),
                           **({"conf_threshold": sens[ch][m][0]} if m in sens[ch] else {}),
                           **({"iou_threshold": sens[ch][m][1]} if m in sens[ch] and sens[ch][m][1] is not None else {})}
                          for m, p in items], "tracking_enabled": True, "tracker_type": trk[ch],
                          "detection_interval": skip[ch]}
        if cascade:
            req.update({"execution_strategy": "cascade"})
        r = api.call("POST", f"/streams/{cid}/models", json=req)
        if r.status_code >= 300:
            print(f"  {R}{cid}: models not set ({r.status_code}) {r.text[:150]}{X}")
            continue
        r = api.call("POST", f"/streams/{cid}/start")
        print(f"  {G}{cid}: added, model = {MODELS[plan[ch]][0]}, starting{X}" if r.status_code < 300
              else f"  {R}{cid}: start failed ({r.status_code}){X}")

    print(f"\n{G}Done.{X} Watch live: http://localhost:8080   |   status table: python scripts/run_all.py --status")
    print(f"{D}A new camera can take 1-2 minutes to show video.{X}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nCancelled.")
        sys.exit(130)
