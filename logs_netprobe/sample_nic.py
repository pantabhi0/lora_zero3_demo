"""Sample one interface's byte counters every 10 ms until killed or argv[3] seconds (default 600)."""
import sys, time
base = f"/sys/class/net/{sys.argv[1]}/statistics/"
end = time.time() + (float(sys.argv[3]) if len(sys.argv) > 3 else 600)
with open(sys.argv[2], "w", buffering=1 << 16) as out:
    out.write("timestamp,rx_bytes,tx_bytes\n")
    while time.time() < end:
        with open(base + "rx_bytes") as r, open(base + "tx_bytes") as t:
            out.write(f"{time.time():.6f},{r.read().strip()},{t.read().strip()}\n")
        time.sleep(0.01)
