
import argparse, csv, json, statistics, sys
from pathlib import Path
from typing import List, Optional, Tuple, Dict

from transformers import BertTokenizer

def read_tsv_rows(tsv_path: Path) -> List[List[str]]:
    rows = []
    if not tsv_path.exists():
        return rows
    with tsv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t", quotechar='"')
        for line in reader:
            rows.append(line)
    return rows

def tokens_length_with_special(tokens_a: List[str], tokens_b: Optional[List[str]]=None) -> int:
    if tokens_b:
        return len(tokens_a) + len(tokens_b) + 3
    return len(tokens_a) + 2

def scan_split(
    tsv_path: Path,
    tokenizer: BertTokenizer,
    col_a: int = 3,
    col_b: Optional[int] = 6
) -> Dict:
    rows = read_tsv_rows(tsv_path)
    if not rows:
        return {"split": tsv_path.stem, "count": 0, "lengths": []}

    lengths = []
    bad_rows = 0


    for i, line in enumerate(rows):
        if i == 0:
            continue
        if len(line) <= col_a:
            bad_rows += 1
            continue

        text_a = (line[col_a] or "").strip()
        text_b = None
        if col_b is not None and len(line) > col_b:
            tb = (line[col_b] or "").strip()
            text_b = tb if tb != "" else None

        tokens_a = tokenizer.tokenize(text_a)
        tokens_b = tokenizer.tokenize(text_b) if text_b else None
        L = tokens_length_with_special(tokens_a, tokens_b)
        lengths.append(L)

    def percentile(arr: List[int], p: float) -> int:
        if not arr:
            return 0
        arr_sorted = sorted(arr)
        k = (len(arr_sorted)-1) * (p/100.0)
        f = int(k)
        c = min(f+1, len(arr_sorted)-1)
        if f == c:
            return arr_sorted[f]
        d0 = arr_sorted[f] * (c - k)
        d1 = arr_sorted[c] * (k - f)
        return int(round(d0 + d1))

    stats = {
        "split": tsv_path.stem,
        "path": str(tsv_path),
        "count": len(lengths),
        "min": min(lengths) if lengths else 0,
        "p50": percentile(lengths, 50) if lengths else 0,
        "p95": percentile(lengths, 95) if lengths else 0,
        "p99": percentile(lengths, 99) if lengths else 0,
        "max": max(lengths) if lengths else 0,
        "mean": round(statistics.mean(lengths), 2) if lengths else 0.0,
        "lengths": lengths,  
        "bad_rows": bad_rows,
    }
    return stats

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="TSV들이 있는 폴더 (train.tsv/dev.tsv/test.tsv)")
    ap.add_argument("--backbone", default="bert-base-multilingual-cased", help="HF 토크나이저 이름")
    ap.add_argument("--splits", nargs="+", default=["train", "dev", "test"], help="스캔할 split 목록")
    ap.add_argument("--col_a", type=int, default=3, help="text(text_a) 칼럼 인덱스 (기본 3)")
    ap.add_argument("--col_b", type=int, default=6, help="text_b 칼럼 인덱스 (없으면 음수)")
    ap.add_argument("--percentile", type=int, default=99, help="추천 max_seq_length 기준 분위수(95, 99)")
    ap.add_argument("--save_json", type=str, default="", help="통계를 JSON으로 저장할 경로")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    tokenizer = BertTokenizer.from_pretrained(args.backbone, do_lower_case=True)

    has_b = args.col_b >= 0
    all_stats = []
    combined_lengths = []

    for sp in args.splits:
        tsv_path = data_dir / f"{sp}.tsv"
        stats = scan_split(tsv_path, tokenizer, col_a=args.col_a, col_b=(args.col_b if has_b else None))
        all_stats.append(stats)
        combined_lengths.extend(stats.get("lengths", []))

    def percentile(arr: List[int], p: float) -> int:
        if not arr:
            return 0
        arr_sorted = sorted(arr)
        k = (len(arr_sorted)-1) * (p/100.0)
        f = int(k)
        c = min(f+1, len(arr_sorted)-1)
        if f == c:
            return arr_sorted[f]
        d0 = arr_sorted[f] * (c - k)
        d1 = arr_sorted[c] * (k - f)
        return int(round(d0 + d1))

    print("=== Per-split stats (BERT input length incl. specials) ===")
    for st in all_stats:
        print(f"{st['split']:>8} | count={st['count']:>6} | min/p50/p95/p99/max="
              f"{st['min']}/{st['p50']}/{st['p95']}/{st['p99']}/{st['max']} | mean={st['mean']} | bad_rows={st['bad_rows']} | path={st.get('path','')}")

    if combined_lengths:
        p = args.percentile
        rec = percentile(combined_lengths, p)
        max_len_cap = 512  
        rec = min(rec, max_len_cap)
        print("\n=== Global recommendation ===")
        print(f"Recommended max_seq_length @ p{p}: {rec} (capped at {max_len_cap})")
    else:
        rec = 0
        print("\nNo data found to recommend max_seq_length.")

    if args.save_json:
        out = {
            "backbone": args.backbone,
            "percentile": args.percentile,
            "per_split": [
                {k: v for k, v in st.items() if k != "lengths"} for st in all_stats
            ],
            "global_recommendation": {
                f"p{args.percentile}": rec
            }
        }
        Path(args.save_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.save_json, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()
