#!/usr/bin/env bash
# HeteroTrain demo launcher (bare-metal). One entrypoint for the 1k campaign:
#   check | sync | hello | single-1k | pair-1k
#   capture [secs] | backup-logs | analyze [1k|all]
# Detailed behavior: docs/superpowers/specs/2026-12-15-demo-metrics-design.md §4.
# Long-running subcommands print the exact command and ask for confirmation
# (set DEMO_ASSUME_YES=1 to skip — smoke tests only).
set -euo pipefail

B_HOST="${B_HOST:-james@192.168.50.2}"
B_DIR="${B_DIR:-/home/james/lora_zero3_demo}"

usage() {
    sed -n '2,7p' "$0" | sed 's/^# //;s/^#//'
}

confirm() {
    local what="$1"
    if [ "${DEMO_ASSUME_YES:-0}" = "1" ]; then
        echo "[DEMO_ASSUME_YES=1] proceeding: $what"
        return 0
    fi
    printf '%s [type yes to continue]: ' "$what"
    read -r ans
    [ "$ans" = "yes" ] || { echo "aborted"; exit 1; }
}

env_rank() {
    if [ -f .env ]; then
        grep -E '^RANK=' .env | tail -1 | cut -d= -f2-
    fi
}

check_env_file() {
    if [ ! -f .env ]; then
        echo "FAIL: missing .env — fill MASTER_ADDR, MASTER_PORT, WORLD_SIZE, RANK, NCCL_SOCKET_IFNAME per Phase 0" >&2
        return 1
    fi
    local missing=""
    local key
    for key in MASTER_ADDR MASTER_PORT WORLD_SIZE RANK NCCL_SOCKET_IFNAME; do
        if ! grep -qE "^${key}=.+" .env; then
            missing="$missing $key"
        fi
    done
    if [ -n "$missing" ]; then
        echo "FAIL: .env missing/empty:$missing" >&2
        return 1
    fi
}

cmd_check() {
    local fail=0
    check_env_file || fail=1
    # shellcheck disable=SC1090
    set -a; . ./.env 2>/dev/null || true; set +a

    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name --format=csv,noheader >/dev/null 2>&1; then
        echo "gpu: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
    else
        echo "FAIL: nvidia-smi/GPU unavailable" >&2
        fail=1
    fi

    if command -v sensors >/dev/null 2>&1; then
        echo "sensors: present"
    else
        echo "warn: sensors missing — CPU temp column will be blank"
    fi
    if ls /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq >/dev/null 2>&1; then
        echo "cpufreq: present"
    else
        echo "warn: cpufreq sysfs missing — CPU freq columns will be blank"
    fi

    local iface="${NCCL_SOCKET_IFNAME:-}"
    if [ -n "$iface" ] && [ -e "/sys/class/net/$iface" ]; then
        echo "nic: $iface mtu=$(cat "/sys/class/net/$iface/mtu" 2>/dev/null) carrier=$(cat "/sys/class/net/$iface/carrier" 2>/dev/null)"
    else
        echo "FAIL: NIC '$iface' not found on this host" >&2
        fail=1
    fi

    if [ -n "${MASTER_ADDR:-}" ]; then
        if ping -c1 -W2 "$MASTER_ADDR" >/dev/null 2>&1; then
            echo "peer ping: $MASTER_ADDR reachable"
        else
            echo "warn: peer $MASTER_ADDR unreachable (B down or cable out?)"
        fi
    fi

    if timeout 10 ssh -o BatchMode=yes -o ConnectTimeout=5 "$B_HOST" true 2>/dev/null; then
        echo "ssh: passwordless OK"
    else
        echo "ssh: UNAVAILABLE — pair-* will use print-command mode"
    fi

    if [ "$fail" -ne 0 ]; then
        echo "check: FAILED (hard failures above)" >&2
        exit 1
    fi
    echo "check: OK (warnings above are non-fatal)"
}

cmd_sync() {
    local excludes=(
        --exclude logs/ --exclude logs_prev_campaign/ --exclude logs_smoke/
        --exclude hf_cache/ --exclude .venv/ --exclude __pycache__/
        --exclude .git/ --exclude .superpowers/ --exclude .env
    )
    if command -v rsync >/dev/null 2>&1; then
        echo "sync plan: rsync -az --delete-excluded(src only paths) . $B_HOST:$B_DIR/ (excludes: ${excludes[*]})"
        confirm "rsync project to $B_HOST:$B_DIR"
        rsync -az "${excludes[@]}" ./ "$B_HOST:$B_DIR/"
    else
        echo "sync plan: rsync missing — scp -r src/ configs/ scripts/ to $B_HOST:$B_DIR/"
        confirm "scp project files to $B_HOST:$B_DIR"
        ssh "$B_HOST" "mkdir -p $B_DIR"
        scp -r src configs scripts "$B_HOST:$B_DIR/"
        scp pyproject.toml uv.lock .env.example "$B_HOST:$B_DIR/" 2>/dev/null || true
    fi
    echo "sync: done"
}

cmd_hello() {
    echo "NCCL smoke test — BOTH nodes must run 'run_demo.sh hello' at ~the same time."
    echo "Both must print: all_reduce ok: tensor[0]=3.0  +  clean exit."
    confirm "run hello_world_dist on this node (rank from .env: $(env_rank))"
    uv run python -m src.hello_world_dist
}

guard_no_active() {
    if [ -f logs/.training_active ]; then
        echo "refusing: logs/.training_active exists — inspect partial artifacts," >&2
        echo "clear it deliberately (rm logs/.training_active) only when understood." >&2
        exit 1
    fi
}

cmd_single() {
    local scale="$1" cfg=""
    case "$scale" in
        1k) cfg="configs/lora_config.yaml" ;;
        *) echo "unknown scale: $scale" >&2; exit 2 ;;
    esac
    guard_no_active
    echo "single-GPU baseline ($scale): uv run python -m src.train_lora --config $cfg"
    confirm "start single-GPU training ($scale)"
    exec uv run python -m src.train_lora --config "$cfg"
}

cmd_pair() {
    local scale="$1" cfg="" tag=""
    shift || true
    local extra="$*"
    case "$scale" in
        1k) cfg="${DEMO_CONFIG:-configs/resolved/2node_1k.yaml}"; tag="2node_1k" ;;
        *) echo "unknown scale: $scale" >&2; exit 2 ;;
    esac
    guard_no_active
    local b_cmd="cd $B_DIR && uv run python -m src.train_lora --config $cfg --distributed $extra"
    local a_cmd="uv run python -m src.train_lora --config $cfg --distributed $extra"

    if ! timeout 10 ssh -o BatchMode=yes -o ConnectTimeout=5 "$B_HOST" true 2>/dev/null; then
        echo "passwordless ssh unavailable — manual two-terminal mode:"
        echo "  B (rank 1): $b_cmd"
        echo "  A (rank 0): $a_cmd"
        echo "Launch B first, then A. Both must print the same resolved-config hash."
        return 0
    fi

    echo "paired run ($scale), one-terminal from A:"
    echo "  B (detached): $b_cmd  (log: logs/demo_${tag}_rank1.log on B)"
    echo "  A (foreground): $a_cmd"
    confirm "launch paired training ($scale) detached-on-B + foreground-on-A"

    local b_log_rel="logs/demo_${tag}_rank1.log"
    local b_pid
    # setsid: detached session/process group (pgid == pid) so the ssh channel
    # closes immediately and kill -- -pid takes out uv + python together.
    b_pid="$(ssh "$B_HOST" "mkdir -p $B_DIR/logs && cd $B_DIR && (PATH=\$HOME/.local/bin:\$PATH setsid uv run python -m src.train_lora --config $cfg --distributed $extra > $b_log_rel 2>&1 < /dev/null & echo \$!)")"
    echo "B pid: $b_pid (log: $B_HOST:$b_log_rel)"

    kill_b() {
        echo "stopping B process group $b_pid ..."
        ssh "$B_HOST" "kill -- -$b_pid 2>/dev/null || kill $b_pid 2>/dev/null || true" || true
    }
    trap kill_b EXIT INT TERM

    # Rank 1 blocks in dist.init_process_group until rank 0 joins and prints
    # its config hash only AFTER that, so the B log is empty pre-join. Wait
    # briefly and confirm B is still alive (catches immediate failures:
    # bad config, missing env, import errors) before starting A.
    sleep 6
    if ! ssh "$B_HOST" "kill -0 $b_pid 2>/dev/null"; then
        echo "B exited before A joined. B log tail:" >&2
        ssh "$B_HOST" "tail -30 $B_DIR/$b_log_rel" >&2 || true
        kill_b
        trap - EXIT INT TERM
        exit 1
    fi
    echo "B alive (waiting at init_process_group). Starting A (rank 0) in foreground..."
    local rc=0
    uv run python -m src.train_lora --config "$cfg" --distributed $extra || rc=$?
    if [ "$rc" -ne 0 ]; then
        echo "A exited rc=$rc (abnormal) — stopping B." >&2
        kill_b
        echo "If B left .training_active under its output dir, inspect it and clear deliberately (never paper over)." >&2
    else
        echo "A exited rc=0; B should finish on its own (same update count)."
        echo "B log: ssh $B_HOST 'tail -f $B_DIR/$b_log_rel'"
    fi
    trap - EXIT INT TERM
    exit "$rc"
}

cmd_backup_logs() {
    guard_no_active
    if [ -e logs_prev_campaign ]; then
        echo "refusing: logs_prev_campaign/ already exists — never overwrite a backup" >&2
        exit 1
    fi
    echo "backup plan: mv logs logs_prev_campaign && mkdir logs"
    confirm "move current logs/ aside (campaign lifecycle 1b)"
    # The packet-capture slice is smoke-run evidence, not a campaign artifact;
    # keep it under the fresh logs/capture so analyze.py's demo_report cites it.
    local cap_tmp=""
    if [ -d logs/capture ]; then
        cap_tmp="$(mktemp -d)"
        mv logs/capture "$cap_tmp/capture"
    fi
    mv logs logs_prev_campaign
    mkdir logs
    if [ -n "$cap_tmp" ]; then
        mv "$cap_tmp/capture" logs/capture
        rmdir "$cap_tmp"
        echo "preserved logs/capture (smoke evidence) in the fresh logs/."
    fi
    echo "done. Next: run_demo.sh sync, then the smokes/campaign."
}

cmd_capture() {
    local secs="${1:-60}"
    echo "capture: scripts/capture.sh $secs (sudo tcpdump on \${NCCL_SOCKET_IFNAME})"
    confirm "start $secs s packet capture"
    exec scripts/capture.sh "$secs"
}

cmd_analyze() {
    local scale="${1:-1k}"
    exec uv run python -m src.analyze --scale "$scale"
}

main() {
    local sub="${1:-}"
    case "$sub" in
        check) cmd_check ;;
        sync) cmd_sync ;;
        hello) cmd_hello ;;
        single-1k) cmd_single 1k ;;
        pair-1k) shift; cmd_pair 1k "$@" ;;
        capture) shift; cmd_capture "${1:-60}" ;;
        backup-logs) cmd_backup_logs ;;
        analyze) shift; cmd_analyze "${1:-1k}" ;;
        *) usage >&2; exit 2 ;;
    esac
}

main "$@"
