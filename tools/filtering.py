import argparse, csv
from pathlib import Path
from PIL import Image
# 이미지 없는 경우를 위해 빈 이미지 대화 별 하나씩 생성


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", required=True, help="train_user.tsv 파일 경로")
    ap.add_argument("--out_dir", required=True, help="빈 이미지 저장 폴더 경로")
    ap.add_argument("--size", type=int, nargs=2, default=[224, 224], help="빈 이미지 크기 (기본 224x224)")
    args = ap.parse_args()

    tsv_path = Path(args.tsv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    made = 0
    skipped = 0
    seen = set()

    with open(tsv_path, "r", encoding="utf-8") as f:
        r = csv.DictReader(f, delimiter="\t")
        for row in r:
            season  = row["season"]
            episode = row["episode"]
            image_id = str(row.get("image_id", "0")).strip()

            if image_id != "0":  
                skipped += 1
                continue

            filename = f"{season}_{episode}_0_0_0.jpg"
            save_path = out_dir / filename

            if filename in seen or save_path.exists():
                continue
            seen.add(filename)

            img = Image.new("RGB", tuple(args.size), color=(255, 255, 255))
            img.save(save_path, format="JPEG", quality=95)
            made += 1

    print(f"[OK] created {made} blank images | skipped {skipped} rows (had image_id)")
    print(f"saved in: {out_dir}")

if __name__ == "__main__":
    main()
