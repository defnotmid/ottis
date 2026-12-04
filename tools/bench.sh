#!/usr/bin/env bash
# Times `ottis say` at a revision on one core. Builds ottis and the
# repositories its CI checks out beside it (oicut, oplat), each at the ref
# CI pins, from git (not the working copies) as the README builds them. Says
# one fixed text once to warm up, then RUNS times pinned to one core, and
# prints the median, minimum and maximum of each phase with where and how it
# ran. Every run must give the same samples; it exits 1 when they differ.
# Linux only; run it on a quiet machine.
#
#   tools/bench.sh OUT_DIR [RUNS]     RUNS defaults to 9; 0 builds and warms up only
#
# The text is TWO_CHUNKS from pocket/tts_test.odin at the revision, with voice
# george, seed 12; the dependencies come from their clones next to ottis
# (../oicut, ../oplat). Env: OTTIS_REV (default HEAD), CPU (default the core
# with the top amd_pstate prefcore ranking, where a lone thread lands).
set -euo pipefail

out=$(realpath -m "${1:?usage: tools/bench.sh OUT_DIR [RUNS]}")
runs=${2:-9}
cd "$(dirname "$0")/.."
ottis_rev=${OTTIS_REV:-HEAD}
voice=george
seed=12

if [[ -e $out ]]; then echo "$out exists: give a new directory" >&2; exit 1; fi

if [[ -z ${CPU:-} ]]; then
	CPU=$(for f in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/amd_pstate_prefcore_ranking; do
		if [[ -r $f ]]; then c=${f#/sys/devices/system/cpu/cpu}; echo "${c%%/*} $(<"$f")"; fi
	done | sort -k2,2nr -k1,1n | head -n1 | cut -d' ' -f1)
	[[ -n $CPU ]] || { echo "no amd_pstate prefcore ranking: set CPU to the core to pin" >&2; exit 1; }
fi

mkdir -p "$out/deps/ottis" "$out/runs"
git archive "$ottis_rev" | tar -x -C "$out/deps/ottis"
# name ref, for each repository the revision's CI checks out beside ottis
deps=$(awk '/repository: *defnotmid\// { n = split($2, r, "/"); name = r[n] }
	name != "" && /ref:/ { print name, $2; name = "" }' "$out/deps/ottis/.github/workflows/ci.yml" 2>/dev/null || true)
[[ -n $deps ]] || { echo "$ottis_rev's CI checks out no dependency" >&2; exit 1; }
while read -r name ref; do
	mkdir -p "$out/deps/$name"
	git -C "../$name" archive "$ref" | tar -x -C "$out/deps/$name"
done <<< "$deps"

sed -n 's/^TWO_CHUNKS :: "\(.*\)"$/\1/p' "$out/deps/ottis/pocket/tts_test.odin" > "$out/text.txt"
[[ -s $out/text.txt ]] || { echo "no TWO_CHUNKS in $ottis_rev's pocket/tts_test.odin" >&2; exit 1; }

build=(odin build "$out/deps/ottis" -o:speed "-collection:deps=$out/deps" "-out:$out/ottis")
"${build[@]}"
say=(taskset -c "$CPU" "$out/ottis" say -f "$out/text.txt" -voice "$voice" -seed "$seed")

cpudir=/sys/devices/system/cpu/cpu$CPU
{
	echo "date      $(date -Is)"
	echo "host      $(uname -r);$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-)"
	echo "core      $CPU: L3 $(cat "$cpudir/cache/index3/size"), governor $(cat "$cpudir/cpufreq/scaling_governor"), prefcore rank $(cat "$cpudir/cpufreq/amd_pstate_prefcore_ranking" 2>/dev/null || echo -), boost $(cat /sys/devices/system/cpu/cpufreq/boost 2>/dev/null || echo -)"
	echo "odin      $(odin version)"
	echo "ottis     $ottis_rev $(git rev-parse "$ottis_rev^{commit}")"
	while read -r name ref; do printf '%-9s %s %s\n' "$name" "$ref" "$(git -C "../$name" rev-parse "$ref^{commit}")"; done <<< "$deps"
	echo "build     ${build[*]}"
	echo "binary    $(stat -c %s "$out/ottis") bytes"
	echo "data      ${OTTIS_DATA:-the default data directory}"
	echo "command   ${say[*]} -o RUN.wav -words RUN.json"
	echo "text      $(<"$out/text.txt")"
	echo "load      before: $(</proc/loadavg)"
	echo "busiest   $(ps -eo pcpu=,comm= --sort=-pcpu | head -n5 | tr -s ' ' | paste -sd';')"
} > "$out/provenance.txt"

run() { # name
	/usr/bin/time -f '%e %U %M' -o "$out/runs/$1.time" \
		"${say[@]}" -o "$out/runs/$1.wav" -words "$out/runs/$1.json" > "$out/runs/$1.log"
}

run warmup
if ((runs == 0)); then
	cat "$out/provenance.txt" "$out/runs/warmup.log"
	exit 0
fi
for ((i = 1; i <= runs; i++)); do run "$(printf 'run%02d' "$i")"; done
echo "load      after: $(</proc/loadavg)" >> "$out/provenance.txt"

# One row per measured run, from say's report and /usr/bin/time:
# 1 audio s, 2 synthesis, 3 load, 4 text, 5 prompt, 6 backbone, 7 flow,
# 8 decode, 9 align (ms), 10 wall s, 11 user s, 12 max RSS KiB, 13 sha256
for f in "$out"/runs/run*.log; do
	awk -v tf="${f%.log}.time" '
		/ s of audio,/ { for (i = 1; i < NF; i++) if ($(i + 1) == "s" && $(i + 2) == "of") { audio = $i; break } }
		/^load / { gsub(/[;,():]/, " "); for (i = 1; i < NF; i++) if (!($i in v)) v[$i] = $(i + 1) }
		/^samples sha256 / { sha = $3 }
		END {
			getline t < tf; split(t, tm, " ")
			print audio, v["synthesis"], v["load"], v["text"], v["prompt"], v["backbone"], v["flow"], v["decode"], v["align"], tm[1], tm[2], tm[3], sha
		}' "$f"
done > "$out/rows.txt"

col() { # awk expression over a row, label
	awk "{ print $1 }" "$out/rows.txt" | sort -g | awk -v label="$2" '
		{ x[NR] = $1 }
		END { m = NR % 2 ? x[(NR + 1) / 2] : (x[NR / 2] + x[NR / 2 + 1]) / 2
		      printf "%-18s median %9.2f   min %9.2f   max %9.2f\n", label, m, x[1], x[NR] }'
}

hashes=$(cut -d' ' -f13 "$out/rows.txt" | sort -u)
warm=$(sed -n 's/^samples sha256 //p' "$out/runs/warmup.log")
same=0
[[ $hashes == "$warm" ]] && same=1
{
	echo "runs      $runs after a warm-up, pinned to core $CPU"
	if ((same)); then echo "samples   $warm in every run"; else echo "samples   DIFFER: warm-up $warm, runs $(paste -sd' ' <<< "$hashes")"; fi
	echo "audio     $(cut -d' ' -f1 "$out/rows.txt" | head -n1) s"
	col '$2' "synthesis ms"
	col '$1 / ($2 / 1000)' "x real time"
	col '100 * $9 / ($1 * 1000)' "align % of audio"
	col '$3' "load ms"
	col '$4' "text ms"
	col '$5' "prompt ms"
	col '$6' "backbone ms"
	col '$7' "flow ms"
	col '$8' "decode ms"
	col '$9' "align ms"
	col '$10' "process wall s"
	col '$11' "process user s"
	col '$12 / 1024' "max RSS MiB"
} > "$out/summary.txt"
cat "$out/provenance.txt" "$out/summary.txt"
((same))
