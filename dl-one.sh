#!/bin/sh
# One throttled, resumable, size-verified download. Usage: dl-one.sh <file>
set -u
cd "$(dirname "$0")" || exit 1
mkdir -p bf16
f="$1"
url="https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B/resolve/main/$f"
exp=$(curl -sIL "$url" | tr -d '\r' | awk 'tolower($1)=="content-length:"{v=$2} END{print v}')
tries=0
while [ $tries -lt 4 ]; do
    tries=$((tries+1))
    curl -sL -C - --retry 3 --connect-timeout 30 --limit-rate 5m -o "bf16/$f" "$url"
    got=$(stat -c%s "bf16/$f" 2>/dev/null || echo 0)
    echo "dl $f attempt=$tries got=$got expected=$exp"
    if [ -n "$exp" ] && [ "$got" = "$exp" ]; then
        echo "OK $f ($got bytes)"
        exit 0
    fi
    sleep 10
done
echo "FAIL $f got=$got expected=$exp"
exit 1
