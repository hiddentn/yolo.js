#!/usr/bin/env bash
# Build from a pristine pjreddie/darknet f6afaab tree, without writing into it.
set -euo pipefail
export LC_ALL=C
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "${1:-.cache/darknet}" && pwd)
out=${2:-.cache/reference}
mkdir -p "$out"
out=$(cd "$out" && pwd)

digest=$(cd "$root" && sha256sum include/darknet.h src/*.[ch] | sha256sum)
if [[ ${digest%% *} != 4a585741c14472bc670162da2fd5aeb8543915200f3a52a48da6331296e3cee7 ]]; then
    echo "Expected unmodified Darknet f6afaab C sources and headers" >&2
    exit 1
fi

zig=${ZIG:-"$out/compiler/ziglang/zig"}
if [[ -z ${ZIG:-} && ! -x $zig ]]; then
    uv pip install --target "$out/compiler" ziglang==0.13.0
fi
[[ $("$zig" version) == 0.13.0 ]] || { echo "Expected Zig 0.13.0" >&2; exit 1; }
export ZIG_GLOBAL_CACHE_DIR="$out/zig-cache"
work=$(mktemp -d "$out/build.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
cp "$root"/src/*.[ch] "$work/"
cd "$work"
rm compare.c  # Not part of Darknet's library.

# Override training settings before parse_network_cfg allocates the first layer.
# Upstream silently accepts truncated weights and some errors exit with status 0.
sed -i '
    /parse_net_options(options, net);/a\    net->batch = net->subdivisions = net->time_steps = 1;
    /fread(\&revision,/a\    if (feof(fp) || ferror(fp)) { fputs("Cannot read weights header\\n", stderr); exit(1); }
    /fprintf(stderr, "Done!/i\    if (feof(fp) || ferror(fp)) { fputs("Incomplete weights\\n", stderr); exit(1); }
' parser.c
sed -i 's/exit(0);/exit(EXIT_FAILURE);/' utils.c image.c

# Preserve IEEE NaNs (especially YOLO9000) and consistent accumulation order.
build() {
    "$zig" cc -target x86_64-linux-gnu.2.17 -mcpu=baseline -std=gnu11 \
        -O3 -g0 -s -ffp-contract=off -fno-sanitize=undefined -Wno-unknown-pragmas \
        -I"$root/include" -I. ./*.c "$here/runner.c" -lm -pthread -o "$1"
    mv "$1" "$out/"
    echo "$out/$1"
}
build darknet-reference

# Second binary for YOLO9000 only: replace the CPU tree softmax, which uses a
# zero temperature and scalar group offsets, with the GPU kernel's indexing
# (blas_kernels.cu softmax_tree_kernel): one softmax per anchor, cell and
# sibling group, class stride w*h, temperature 1. Everything after the
# softmax (hierarchy, thresholds, boxes, NMS) stays upstream code.
pattern='softmax_cpu(net.input + count, group_size, l.batch, l.inputs, l.n\*l.w\*l.h, 1, l.n\*l.w\*l.h, l.temperature, l.output + count);'
grep -q "$pattern" region_layer.c
sed -i "s|$pattern|for (int a = 0; a < l.batch*l.n; ++a) for (int s = 0; s < l.w*l.h; ++s) { int o = entry_index(l, 0, 0, l.coords + 1) + a*(l.inputs/l.n) + l.softmax_tree->group_offset[i]*l.w*l.h + s; softmax(net.input + o, group_size, 1, l.w*l.h, l.output + o); }|" region_layer.c
grep -q 'softmax(net.input + o, group_size, 1' region_layer.c
build darknet-reference-treefix
