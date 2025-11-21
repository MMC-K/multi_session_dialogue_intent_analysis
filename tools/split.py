import argparse, csv, random
from pathlib import Path
from collections import defaultdict

def read_tsv(path):
    with open(path, "r", encoding="utf-8") as f:
        r = csv.DictReader(f, delimiter="\t")
        rows = list(r)
    return r.fieldnames, rows

def group_by_episode(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row.get("episode","")].append(row)
    return groups

def split_episodes(episodes, ratios, seed=42):
    """episodes: list[str] | ratios: (train, dev, test) sum≈1.0"""
    rng = random.Random(seed)
    eps = episodes[:]
    rng.shuffle(eps)
    n = len(eps)
    t_ratio, d_ratio, v_ratio = ratios
    n_train = int(round(n * t_ratio))
    n_dev   = int(round(n * d_ratio))
    n_test  = max(0, n - n_train - n_dev)
    train_eps = set(eps[:n_train])
    dev_eps   = set(eps[n_train:n_train+n_dev])
    test_eps  = set(eps[n_train+n_dev:])
    return train_eps, dev_eps, test_eps

def write_tsv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header, delimiter="\t")
        w.writeheader()
        for r in rows:
            w.writerow(r)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", required=True, help="입력 TSV (season, episode, clip, text, label, image_id)")
    ap.add_argument("--out_dir", required=True, help="출력 폴더")
    ap.add_argument("--train_ratio", type=float, default=0.8)
    ap.add_argument("--dev_ratio",   type=float, default=0.1)
    ap.add_argument("--test_ratio",  type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    header, rows = read_tsv(args.tsv)
    groups = group_by_episode(rows)
    episodes = list(groups.keys())

    s = args.train_ratio + args.dev_ratio + args.test_ratio
    if s > 0:
        ratios = (args.train_ratio/s, args.dev_ratio/s, args.test_ratio/s)
    else:
        ratios = (0.8, 0.1, 0.1)

    train_eps, dev_eps, test_eps = split_episodes(episodes, ratios, args.seed)

    train_rows, dev_rows, test_rows = [], [], []
    for ep, rs in groups.items():
        if ep in train_eps:
            train_rows.extend(rs)
        elif ep in dev_eps:
            dev_rows.extend(rs)
        else:
            test_rows.extend(rs)

    out_dir = Path(args.out_dir)
    write_tsv(out_dir/"train.tsv", header, train_rows)
    write_tsv(out_dir/"dev.tsv",   header, dev_rows)
    write_tsv(out_dir/"test.tsv",  header, test_rows)

    print("[OK] Split done")
    print(f"  episodes: total={len(episodes)} | train={len(train_eps)} dev={len(dev_eps)} test={len(test_eps)}")
    print(f"  rows    : total={len(rows)} | train={len(train_rows)} dev={len(dev_rows)} test={len(test_rows)}")
    print(f"  saved to: {out_dir}")

if __name__ == "__main__":
    main()
