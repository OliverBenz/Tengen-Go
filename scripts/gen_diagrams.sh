#!/bin/bash
# Regenerates the clang-uml diagrams of every project with a .clang-uml (e.g. src/game/core).
# Output goes to <project>/docs/diagrams: the Mermaid source (.mmd) and its rendering (.svg) for the README.
#   ./gen_diagrams.sh                  All projects.
#   ./gen_diagrams.sh src/game/core    Only this project.
# Uses the compile database of a configured build; it needs no build. Set BUILD_DIR to pick another one.
# Projects are generated in parallel, one job per core; set JOBS=<n> to limit.
# Renders with mermaid-cli: mmdc if installed, otherwise npx fetches @mermaid-js/mermaid-cli. Needs Node.js either way.

set -euo pipefail
cd "$(dirname "$0")/.."

buildDir=${BUILD_DIR:-build/Linux64-Debug}
maxJobs=${JOBS:-$(nproc)}

# Check everything up front, before any work starts.
if ! command -v clang-uml >/dev/null; then
	echo "clang-uml not found. Install it from https://github.com/bkryza/clang-uml." >&2
	exit 1
fi
if ! command -v node >/dev/null; then
	echo "node not found. Install Node.js." >&2
	exit 1
fi
if command -v mmdc >/dev/null; then
	mmdc=(mmdc)
elif command -v npx >/dev/null; then
	mmdc=(npx -y @mermaid-js/mermaid-cli)
else
	echo "mermaid-cli not found. Install Node.js with npx, or mmdc with: npm install -g @mermaid-js/mermaid-cli" >&2
	exit 1
fi
if [ ! -f "$buildDir/compile_commands.json" ]; then
	echo "No compile database in $buildDir. Configure that build first, or set BUILD_DIR." >&2
	exit 1
fi
if ! [[ $maxJobs =~ ^[1-9][0-9]*$ ]]; then
	echo "Invalid JOBS '$maxJobs'. Use a positive integer." >&2
	exit 1
fi

if [ $# -gt 0 ]; then
	configs=("${1%/}/.clang-uml")
	if [ ! -f "${configs[0]}" ]; then
		echo "No .clang-uml found at ${configs[0]}." >&2
		exit 1
	fi
else
	mapfile -t configs < <(find src -name .clang-uml | sort)
	if [ ${#configs[@]} -eq 0 ]; then
		echo "No .clang-uml found below src/." >&2
		exit 1
	fi
fi

# The database holds GCC's flags. Clang rejects Qt's -mno-direct-extern-access, so drop it from a copy.
# Diagrams need no warnings: -w below silences GCC-only ones like -Wlogical-op and clang-only errors from -Werror.
umlDir="$buildDir/clang-uml"
mkdir -p "$umlDir"
sed 's/ -mno-direct-extern-access//g' "$buildDir/compile_commands.json" >"$umlDir/compile_commands.json"
umlDir=$(cd "$umlDir" && pwd)

# Keep the SVGs simple for non-browser renderers (editor previews): plain SVG text instead of HTML labels,
# and a real background rectangle instead of a CSS background, which they ignore.
mermaidConfig="$umlDir/mermaid.json"
echo '{ "htmlLabels": false, "flowchart": { "htmlLabels": false }, "class": { "htmlLabels": false } }' >"$mermaidConfig"
addBackground='
const fs = require("fs");
const file = process.argv[1];
let svg = fs.readFileSync(file, "utf8");
const [x, y, w, h] = svg.match(/viewBox="([^"]+)"/)[1].split(/\s+/);
svg = svg.replace(/(<svg[^>]*>)/, `$1<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="white"/>`);
fs.writeFileSync(file, svg);'

generate() {
	local project diagram svg
	project=$(dirname "$1")
	rm -f "$project"/docs/diagrams/*.mmd "$project"/docs/diagrams/*.svg
	clang-uml -q -c "$1" -d "$umlDir" -g mermaid --add-compile-flag -w
	for diagram in "$project"/docs/diagrams/*.mmd; do
		svg="${diagram%.mmd}.svg"
		"${mmdc[@]}" -q -c "$mermaidConfig" -i "$diagram" -o "$svg"
		node -e "$addBackground" "$svg"
	done
	echo "Generated diagrams for $project"
}

failed=0
# Waits until fewer than $1 jobs are running, remembering any that failed.
waitForJobs() {
	while [ "$(jobs -rp | wc -l)" -ge "$1" ]; do
		wait -n || failed=1
	done
}

clang-uml --version | head -n 1
for config in "${configs[@]}"; do
	waitForJobs "$maxJobs"
	generate "$config" &
done
waitForJobs 1
exit "$failed"