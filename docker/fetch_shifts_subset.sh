#!/bin/bash
# Fetch only the Shifts SDC members JOODU needs, with HTTP range requests into the
# upstream tar files (skips the 67 GB of BEV renders and, unless TRAIN=1, the 61 GB train set):
#   evaluation.tar.gz  5.96 GB  -> <out>/canonical-eval-data/evaluation
#   development.tar.gz 5.58 GB  -> <out>/canonical-trn-dev-data/development  (DEV=1, default)
# Usage: docker/fetch_shifts_subset.sh <out> ; parallel connections: PAR=16
set -eu
OUT=$1; PAR=${PAR:-16}
U=https://storage.yandexcloud.net/yandex-research/shifts/sdc
mkdir -p "$OUT/canonical-eval-data" "$OUT/canonical-trn-dev-data"

get() {  # url first last dest
  local url=$1 s=$2 e=$3 dest=$4 ch=$((64*1024*1024)) off i=0
  mkdir -p "$dest.parts"
  off=$s
  while [ "$off" -le "$e" ]; do
    printf "%06d %d %d\n" $i $off $(( off+ch-1 > e ? e : off+ch-1 ))
    off=$((off+ch)); i=$((i+1))
  done > "$dest.parts/list"
  xargs -P "$PAR" -L 1 sh -c 'for t in 1 2 3 4 5; do
      [ -f "$3/$0" ] && [ "$(stat -c%s "$3/$0")" -eq $(($2-$1+1)) ] && exit 0
      curl -s --max-time 900 -r "$1-$2" "$4" -o "$3/$0"; done; exit 1' \
    < <(awk -v d="$dest.parts" -v u="$url" '{print $1, $2, $3, d, u}' "$dest.parts/list")
  awk -v d="$dest.parts" '{print d"/"$1}' "$dest.parts/list" | xargs cat > "$dest"
  rm -rf "$dest.parts"
}

# byte ranges of the members inside the upstream tar files (from their tar headers)
get $U/canonical-eval-data.tar 5325999616 11290271894 "$OUT/evaluation.tar.gz"
mkdir -p "$OUT/canonical-eval-data/evaluation"
tar xzf "$OUT/evaluation.tar.gz" -C "$OUT/canonical-eval-data/evaluation" && rm "$OUT/evaluation.tar.gz"
if [ "${DEV:-1}" = 1 ]; then
  get $U/canonical-trn-dev-data.tar 1024 5581100871 "$OUT/development.tar.gz"
  mkdir -p "$OUT/canonical-trn-dev-data/development"
  tar xzf "$OUT/development.tar.gz" -C "$OUT/canonical-trn-dev-data/development" && rm "$OUT/development.tar.gz"
fi
echo "[fetch] done: $(find "$OUT" -name '*.pb' | wc -l) scenes"
