import argparse, csv, pickle
from pathlib import Path
from tqdm import tqdm
import numpy as np

def zero_frame(dim: int = 768) -> np.ndarray:
    return np.zeros((1, dim), dtype=np.float32)

def make_seq(frames: int, dim: int, share: bool) -> list:
    z = zero_frame(dim)
    if share:
        return [z] * frames
    else:
        return [zero_frame(dim) for _ in range(frames)]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", required=True,
                    help="TSV 경로 (season,episode,clip,text,label,image_id)")
    ap.add_argument("--out_pkl", required=True, help="출력 오디오 피처 pkl 경로")
    ap.add_argument("--frames", type=int, default=1,
                    help="클립당 프레임 반복 수(기본=1, 최대 180)")
    ap.add_argument("--dim", type=int, default=768, help="오디오 임베딩 차원(기본=768)")
    ap.add_argument("--no_share", action="store_true")
    args = ap.parse_args()

    FRAMES = max(1, min(args.frames, 180))
    DIM = max(1, args.dim)
    SHARE = not args.no_share

    feats = {}
    total = 0

    with open(args.tsv, "r", encoding="utf-8") as f:
        r = csv.DictReader(f, delimiter="\t")
        for row in tqdm(r, desc="rows"):
            total += 1
            season  = row.get("season", "KOM")
            episode = row.get("episode", "")
            clip    = row.get("clip", "")
            key = f"{season}_{episode}_{clip}"
            feats[key] = make_seq(FRAMES, DIM, SHARE)

    Path(args.out_pkl).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_pkl, "wb") as f:
        pickle.dump(feats, f, protocol=4)

    print(f"[OK] audio pkl saved: {args.out_pkl}")
    print(f"  items={len(feats)} | frames={FRAMES} | dim={DIM} | share_frames={SHARE}")
    print(f"  from TSV rows={total}")

if __name__ == "__main__":
    main()
