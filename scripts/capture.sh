#!/usr/bin/env bash
# Short tcpdump slice on the direct training link + text summary.
# Usage: scripts/capture.sh [seconds]   (default 60)
# Writes logs/capture/capture_<host>_<ts>.pcap and .summary.txt next to it.
# Requires tcpdump (sudo). No tshark needed.
set -euo pipefail

SECS="${1:-60}"
if [ ! -f .env ]; then
    echo "missing .env — fill MASTER_ADDR, MASTER_PORT, WORLD_SIZE, RANK, NCCL_SOCKET_IFNAME per Phase 0" >&2
    exit 1
fi
# shellcheck disable=SC1091
set -a; . ./.env; set +a
IFACE="${NCCL_SOCKET_IFNAME:?NCCL_SOCKET_IFNAME unset in .env}"

if ! command -v tcpdump >/dev/null 2>&1; then
    echo "tcpdump not found — cannot capture" >&2
    exit 1
fi
if [ ! -e "/sys/class/net/$IFACE" ]; then
    echo "interface $IFACE does not exist on this host" >&2
    exit 1
fi

mkdir -p logs/capture
STAMP="$(date +%Y%m%d-%H%M%S)"
HOST="$(hostname)"
BASE="logs/capture/capture_${HOST}_${STAMP}"
PCAP="${BASE}.pcap"
SUMMARY="${BASE}.summary.txt"

echo "capturing ${SECS}s on $IFACE -> $PCAP (sudo tcpdump)"
sudo timeout "$SECS" tcpdump -i "$IFACE" -w "$PCAP" -U 2>/dev/null || true
# timeout(1) exits 124 on normal expiry — pcap is still valid. Any other
# failure leaves no/invalid pcap; the summary says so honestly.
if [ ! -s "$PCAP" ]; then
    {
        echo "capture: no packets written (link down or permission error)"
        echo "iface: $IFACE  host: $HOST  requested_seconds: $SECS"
    } > "$SUMMARY"
    echo "wrote $SUMMARY (empty capture)" >&2
    exit 0
fi

{
    echo "capture: $PCAP"
    echo "host: $HOST  iface: $IFACE  requested_seconds: $SECS"
    echo "total_packets: $(tcpdump -nr "$PCAP" 2>/dev/null | wc -l)"
    echo "--- protocol tally (top lines) ---"
    tcpdump -nn -r "$PCAP" 2>/dev/null | awk '{
        if ($0 ~ /calculates checksums|tcpdump:/) next
        proto = "other"
        if ($0 ~ / TCP /) proto = "TCP"
        else if ($0 ~ / UDP /) proto = "UDP"
        else if ($0 ~ /ARP/) proto = "ARP"
        else if ($0 ~ /ICMP/) proto = "ICMP"
        else if ($0 ~ /IP /) proto = "IP-other"
        count[proto]++
    } END { for (p in count) print count[p], p }' | sort -rn | head -10
    echo "--- packet length histogram (IP total length, bytes) ---"
    tcpdump -nn -vr "$PCAP" 2>/dev/null | awk '
        /length/ {
            for (i = 1; i <= NF; i++) if ($i == "length") { len = $(i+1) + 0; break }
            if (len <= 128) a++
            else if (len <= 512) b++
            else if (len <= 1024) c++
            else if (len <= 1500) d++
            else e++
        }
        END {
            printf "<=128: %d\n129-512: %d\n513-1024: %d\n1025-1500: %d\n>1500: %d\n", a, b, c, d, e
        }'
    echo "--- top talker IPs ---"
    tcpdump -nn -r "$PCAP" 2>/dev/null | awk '{print $3}' | grep -E '^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+\.' \
        | sed 's/\.[0-9]*$//' | sort | uniq -c | sort -rn | head -5
} > "$SUMMARY"

echo "wrote $SUMMARY"
cat "$SUMMARY"
