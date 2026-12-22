"""Lend the face search to one friend through a private, temporary link.

Run: python share.py photos [more photo folders]
Needs cloudflared (free, no account). The app keeps running on this computer; the link
stops working as soon as this window is closed.
"""
import json
import os
import re
import secrets
import shutil
import socket
import ssl
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

MESSAGE = """Hey! Can you test my project? 2 min \U0001F64F
It finds your event photos with a face scan: {link}

Pick your city, take 4 selfies, and tap "That's me" on any it missed.
Then tell me: how many found, how many wrong, how many you added?

Selfies aren't saved. Please don't forward the link."""


def find_cloudflared():
    places = [shutil.which("cloudflared"),
              Path(os.getenv("LOCALAPPDATA", "")) / "Microsoft/WinGet/Links/cloudflared.exe",
              Path(os.getenv("ProgramFiles(x86)", "")) / "cloudflared/cloudflared.exe",
              Path(os.getenv("ProgramFiles", "")) / "cloudflared/cloudflared.exe"]
    return next((str(p) for p in places if p and Path(p).is_file()), None)


def find_link(lines):
    """cloudflared prints the address inside a box in its log."""
    for line in lines:
        m = re.search(r"https://[a-z0-9]+(?:-[a-z0-9]+)+\.trycloudflare\.com", line)
        if m:
            return m.group(0)
    return None


def lookup(host):
    """Address of the host, asked directly from two public name services. Asking
    Windows too early would make it remember "not found" for minutes."""
    for url in (f"https://cloudflare-dns.com/dns-query?name={host}&type=A",
                f"https://dns.google/resolve?name={host}&type=A"):
        request = urllib.request.Request(url, headers={"Accept": "application/dns-json"})
        try:
            with urllib.request.urlopen(request, timeout=8) as reply:
                for answer in json.load(reply).get("Answer", []):
                    if answer.get("type") == 1:
                        return answer["data"]
        except (OSError, ValueError):
            continue
    return None


def really_opens(host, address):
    """Open the link like a visitor would, and look for this app's own reply."""
    ask = f"GET / HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n"
    try:
        with socket.create_connection((address, 443), timeout=10) as plain:
            with ssl.create_default_context().wrap_socket(plain, server_hostname=host) as safe:
                safe.sendall(ask.encode())
                reply = b""
                while chunk := safe.recv(4096):
                    reply += chunk
        return b"Please open the full link" in reply
    except OSError:
        return False


def works_here(host):
    try:
        socket.getaddrinfo(host, 443)
        return True
    except OSError:
        return False


PATIENCE = 200    # checks, 3 seconds apart: Cloudflare can take minutes to publish a name


def open_tunnel(tool, protocol, log):
    """Start one tunnel and return (process, link), or (None, None) if it never opens."""
    log(f"--- trying {protocol}")
    tunnel = subprocess.Popen([tool, "tunnel", "--no-autoupdate", "--protocol", protocol,
                               "--url", "http://127.0.0.1:8200"], stdout=subprocess.DEVNULL,
                              stderr=subprocess.PIPE, text=True, encoding="utf-8",
                              errors="replace")
    found = {}

    def read_log():                      # must go on, or the tunnel would freeze
        for line in tunnel.stderr:
            log(line.rstrip())
            link = find_link([line])
            if link:
                found.setdefault("link", link)

    threading.Thread(target=read_log, daemon=True).start()
    address = None
    for n in range(PATIENCE):
        if n and n % 20 == 0:
            print(f"  still waiting for Cloudflare ({n // 20} min)...")
        time.sleep(3)
        if tunnel.poll() is not None:
            break
        if "link" not in found:
            continue
        host = found["link"].removeprefix("https://")
        address = address or lookup(host)
        ok = bool(address) and really_opens(host, address)
        log(f"check: {host} address={address} opens={ok}")
        if ok:
            return tunnel, found["link"]
    if tunnel.poll() is None:
        tunnel.terminate()
    return None, None


def main(folders):
    tool = find_cloudflared()
    if not tool:
        raise SystemExit("cloudflared is not installed")
    code = secrets.token_urlsafe(9)
    env = {**os.environ, "GUEST_CODE": code, "PYTHONIOENCODING": "utf-8"}
    app = subprocess.Popen([sys.executable, "guest.py", "serve", *folders], env=env)
    tunnel = None
    with open("output/tunnel.log", "w", encoding="utf-8") as file:
        def log(text):
            file.write(f"{time.strftime('%H:%M:%S')} {text}\n")
            file.flush()

        try:
            time.sleep(6)
            if app.poll() is not None:
                raise SystemExit("The app could not start. Is another face demo window open?")
            for n, protocol in enumerate(("http2", "quic"), 1):
                print(f"Creating a link and testing it (try {n} of 2, up to 10 minutes)...")
                tunnel, link = open_tunnel(tool, protocol, log)
                if link:
                    break
            else:
                raise SystemExit("Cloudflare did not publish a working link. Please try later.")
            text = MESSAGE.format(link=f"{link}/?code={code}")
            Path("output/whatsapp_message.txt").write_text(text, encoding="utf-8")
            if os.name == "nt":
                subprocess.run("clip", input=text.encode("utf-16"), check=False)
                os.startfile(Path("output/whatsapp_message.txt").resolve())
            print(f"\nTESTED, IT WORKS: {link}/?code={code}")
            print("The WhatsApp message is copied. Open WhatsApp and press Ctrl+V.")
            if not works_here(link.removeprefix("https://")):
                print("NOTE: this laptop's own network cannot open the link, but others can.")
            print("Keep this window open while your friend tests. Close it to stop sharing.\n")
            tunnel.wait()
            print("The link has stopped. Start again for a new one.")
        except KeyboardInterrupt:
            pass
        finally:
            for p in (tunnel, app):
                if p and p.poll() is None:
                    p.terminate()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(sys.argv[1:])
