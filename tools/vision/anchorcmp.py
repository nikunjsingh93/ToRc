#!/usr/bin/env python3
"""Compare torc-vit's stage anchors against llama.cpp's mtmd-debug dump, value by value.

A stage sum can match while the rows are in the wrong order, or while one row is wrong and another
cancels it, so the check is repeated on the printed values. mtmd-debug prints three rows at each end
of a stage and three features at each end of a row; torc-vit --probe prints the same shape.

    llama-mtmd-debug -m <text.gguf> --mmproj <mmproj.gguf> -p encode -n 64 --image <file> -t 8 --no-warmup \
        > golden.log
    torc-vit <mmproj.gguf> rainbow 64 8 --probe > torc.log
    python3 anchorcmp.py golden.log torc.log
"""
import re
import sys

# torc stage -> the node llama.cpp names it
MAP = [("inp", "inp_pos_emb")]
MAP += [(f"blk.{n}.res2", f"layer_out-{n}") for n in range(27)]
MAP += [("post_ln", "norm_b-27"), ("mm0", "ffn_gelu"), ("emb", "node_822")]

NUM = r"-?\d+\.?\d*(?:[eE][-+]?\d+)?"
head = re.compile(r"^\s*common_debug_cb_eval:\s*(\S+) = \(f32\)\s+\S+\(.*\) = \{(\d+), (\d+), 1, 1\}")
rowline = re.compile(rf"^\s*\[\s*({NUM}),\s*({NUM}),\s*({NUM}),\s*\.\.\.,\s*({NUM}),\s*({NUM}),\s*({NUM})\s*\],?")
sumline = re.compile(rf"^\s*sum = ({NUM})")
anchor = re.compile(rf"^anchor (\S+) row (\d+): ({NUM}) ({NUM}) ({NUM}) \.\. ({NUM}) ({NUM}) ({NUM})")


def golden(path):
    """node -> ({row index: [6 values]}, sum) for the nodes we ask for"""
    names = {g for _, g in MAP}
    res, cur, rows, nrow = {}, None, [], 16
    with open(path) as fh:
        for line in fh:
            if cur is None:
                m = head.match(line)
                if m and m.group(1) in names:
                    cur, rows, nrow = m.group(1), [], int(m.group(3))
                continue
            m = rowline.match(line)
            if m:
                rows.append([float(v) for v in m.groups()])
                continue
            m = sumline.match(line)
            if m:
                idx = [0, 1, 2] + ([nrow - 3, nrow - 2, nrow - 1] if nrow > 3 else [])
                res[cur] = (dict(zip(idx, rows[: len(idx)])), float(m.group(1)))
                cur = None
    return res


def torc(path):
    """stage -> {row index: [6 values]}"""
    res = {}
    with open(path) as fh:
        for line in fh:
            m = anchor.match(line)
            if m:
                res.setdefault(m.group(1), {})[int(m.group(2))] = [float(v) for v in m.groups()[2:]]
    return res


def main():
    gold_path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/golden-rainbow-64.log"
    torc_path = sys.argv[2] if len(sys.argv) > 2 else "/tmp/torc-anchor.txt"
    g, t = golden(gold_path), torc(torc_path)
    print(f"{'torc stage':16s} {'golden node':14s} {'rows':>4s} {'max diff':>9s} {'mean diff':>9s} "
          f"{'mean |v|':>9s} {'rel':>7s} {'golden sum':>12s}")
    worst = []
    for own, gold in MAP:
        if own not in t or gold not in g:
            print(f"{own:16s} {gold:14s}  MISSING torc={own in t} golden={gold in g}")
            continue
        grows, gsum = g[gold]
        trows = t[own]
        common = sorted(set(grows) & set(trows))
        pairs = [(a, b) for i in common for a, b in zip(grows[i], trows[i])]
        if not pairs:
            print(f"{own:16s} {gold:14s}  no row index in common {sorted(grows)} vs {sorted(trows)}")
            continue
        diffs = [abs(a - b) for a, b in pairs]
        scale = sum(abs(a) for a, _ in pairs) / len(pairs)
        mx, mn = max(diffs), sum(diffs) / len(diffs)
        rel = mn / scale if scale else 0.0
        worst.append((rel, own, gold))
        print(f"{own:16s} {gold:14s} {len(common):4d} {mx:9.4f} {mn:9.4f} {scale:9.4f} {rel * 100:6.2f}% {gsum:12.3f}")
    worst.sort(reverse=True)
    print("\nworst stages by mean difference against the size of the values:")
    for rel, own, gold in worst[:6]:
        print(f"  {own} vs {gold}: {rel * 100:.2f}%")


if __name__ == "__main__":
    main()
