#!/usr/bin/env bash
# Short tcpdump slice on the direct training link + text summary.
# Usage: scripts/capture.sh [seconds]   (default 60)
#        scripts/capture.sh --summarize <existing.pcap>
# Writes logs/capture/capture_<host>_<ts>.pcap and .summary.txt next to it.
# Requires tcpdump (sudo). No tshark needed.
set -euo pipefail

if [ ! -f .env ]; then
    echo "missing .env — fill MASTER_ADDR, MASTER_PORT, WORLD_SIZE, RANK, NCCL_SOCKET_IFNAME per Phase 0" >&2
    exit 1
fi
# shellcheck disable=SC1091
set -a; . ./.env; set +a
IFACE="${NCCL_SOCKET_IFNAME:?NCCL_SOCKET_IFNAME unset in .env}"
HOST="$(hostname)"

if ! command -v tcpdump >/dev/null 2>&1; then
    echo "tcpdump not found — cannot capture" >&2
    exit 1
fi
if [ ! -e "/sys/class/net/$IFACE" ]; then
    echo "interface $IFACE does not exist on this host" >&2
    exit 1
fi

summarize() {
    local pcap="$1" summary="$2" secs="$3"
    local mtu speed mss
    mtu="$(cat "/sys/class/net/$IFACE/mtu" 2>/dev/null || echo "?")"
    speed="$(cat "/sys/class/net/$IFACE/speed" 2>/dev/null || echo "?")"
    mss="$(tcpdump -nn -r "$pcap" 2>/dev/null | grep -o 'mss [0-9]*' \
        | awk '{print $2}' | sort -rn | head -1 || true)"
    [ -n "$mss" ] || mss=1460
    {
        echo "capture: $pcap"
        echo "host: $HOST  iface: $IFACE  requested_seconds: $secs"
        echo "link: mtu=$mtu  speed_mbps=$speed  observed_mss=$mss"
        echo "total_packets: $(tcpdump -nr "$pcap" 2>/dev/null | wc -l)"
        echo "pcap_bytes: $(stat -c %s "$pcap" 2>/dev/null || echo "?")"
        echo "--- protocol tally (IP header lines) ---"
        tcpdump -nn -vr "$pcap" 2>/dev/null | awk '
            /^[0-9][0-9]:[0-9][0-9]:[0-9][0-9]\./ {
                if ($0 ~ /proto TCP/) p = "TCP"
                else if ($0 ~ /proto UDP/) p = "UDP"
                else if ($0 ~ /proto ICMP/) p = "ICMP"
                else if ($0 ~ /ARP/) p = "ARP"
                else p = "other"
                count[p]++
            }
            END { for (p in count) print count[p], p }' | sort -rn | head -10
        echo "--- packet length histogram (IP total length, bytes) ---"
        tcpdump -nn -vr "$pcap" 2>/dev/null | awk -v mss="$mss" '
            /^[0-9][0-9]:[0-9][0-9]:[0-9][0-9]\./ && /length/ {
                for (i = 1; i <= NF; i++) if ($i == "length") { len = $(i+1) + 0; break }
                bytes += len
                if (len <= 128) a++
                else if (len <= 512) b++
                else if (len <= 1024) c++
                else if (len <= 1500) d++
                else { e++; segs += int((len - 41 + mss) / mss) }
            }
            END {
                printf "<=128: %d\n129-512: %d\n513-1024: %d\n1025-1500: %d\n>1500: %d\n", a, b, c, d, e
                printf "total_ip_bytes: %d\n", bytes
                printf "on_wire_segments_est: %d (MSS %d -> <=%d B IP packets)\n", a + b + c + d + segs, mss, mss + 40
                print "note: IP lengths >1500 are TSO/GRO super-packets from the capturing host NIC;"
                print "note: on the wire they are segmented to MTU-bounded frames (see link line)."
            }'
        echo "--- top talker IPs ---"
        tcpdump -nn -r "$pcap" 2>/dev/null | awk '{print $3}' | grep -E '^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+\.' \
            | sed 's/\.[0-9]*$//' | sort | uniq -c | sort -rn | head -5
    } > "$summary"
}

if [ "${1:-}" = "--summarize" ]; then
    PCAP_ARG="${2:?usage: scripts/capture.sh --summarize <pcap> [secs]}"
    SUMMARY="${PCAP_ARG%.pcap}.summary.txt"
    summarize "$PCAP_ARG" "$SUMMARY" "${3:-n/a}"
    echo "wrote $SUMMARY"
    cat "$SUMMARY"
    exit 0
fi

SECS="${1:-60}"
mkdir -p logs/capture
STAMP="$(date +%Y%m%d-%H%M%S)"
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

summarize "$PCAP" "$SUMMARY" "$SECS"
echo "wrote $SUMMARY"
cat "$SUMMARY"
