"""Use upstream assets without redistributing them in this repository."""
from hashlib import sha256
from http.client import IncompleteRead
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from .catalog import ROOT

GENISOM_REV = "4b288f7693e80d78b281001fb5125fb9cbc42106"
UPSTREAM = {
    **{folder: f"zsibot/genisom_model/{GENISOM_REV}/{folder}"
       for folder in ("genisom_l2", "genisom_l2_w", "genisom_l2_w_ultra")},
    "ffr_aegis_ultra": "zsibot/zsibot_model/286d4ebc2f7169629b8be3a1a32d094d010b74a7/zsl-1",
    "go2": ("fan-ziqi/robot_lab/26acb225aad129e222da7a34ba11f39e29b73e39/"
            "source/robot_lab/robot_lab/assets/data/Robots/unitree/go2_description"),
}


def download(url):
    for attempt in range(4):
        try:
            with urlopen(url, timeout=30) as response:
                return response.read()
        except (HTTPError, URLError, TimeoutError, ConnectionError, IncompleteRead) as exc:
            if isinstance(exc, HTTPError) and exc.code not in (408, 429, 500, 502, 503, 504):
                raise
            if attempt == 3:
                raise RuntimeError(f"Failed to download {url}; rerun --fetch to resume") from exc
            sleep(2**attempt)


def ensure_inputs(fetch, manifest="demo.sha256", *, profile=None):
    verified = {}
    for line in (ROOT/"configs"/manifest).read_text().splitlines():
        expected, name = line.split()
        robot, relative = name.split("/", 1)
        if profile is not None and robot != profile:
            continue
        path = ROOT/"assets/source"/name
        if path.exists():
            if sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Unexpected asset hash, refusing to overwrite {path}")
            verified[expected] = path
            continue
        if not fetch:
            raise FileNotFoundError(f"{name}: supply local assets or use --fetch")
        url = f"https://raw.githubusercontent.com/{UPSTREAM[robot]}/{relative}"
        content = verified[expected].read_bytes() if expected in verified else download(url)
        if sha256(content).hexdigest() != expected:
            raise ValueError(f"Hash mismatch for {name}")
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as out:
            out.write(content)
        verified[expected] = path
