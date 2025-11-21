import argparse, csv, json
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", required=True, help="train_user.tsv (season,episode,clip,text,label,image_id)")
    ap.add_argument("--img_root", required=True, help="IMG 디렉토리 (season_episode_imageid_suffix1_0.jpg 저장 위치)")
    ap.add_argument("--speaker_json", required=True, help="speaker_annotation.json")
    ap.add_argument("--out_tsv", required=True, help="결과 상세 TSV 저장 경로")
    ap.add_argument("--out_txt", default=None, help="파일명만 모은 txt 저장 경로(옵션)")
    args = ap.parse_args()

    tsv_path = Path(args.tsv)
    img_root = Path(args.img_root)
    spk = json.loads(Path(args.speaker_json).read_text(encoding="utf-8"))

    # (season, episode, image_id) -> occurrence count => suffix1 = occ*10
    occ = {}

    detailed_rows = []
    missing_only_names = []

    with open(tsv_path, "r", encoding="utf-8") as f:
        r = csv.DictReader(f, delimiter="\t")
        for row in r:
            season  = row.get("season", "KOM")
            episode = row.get("episode", "")
            clip    = row.get("clip", "")
            text    = (row.get("text") or "").replace("\t"," ").strip()
            label   = row.get("label", "")
            image_id = str(row.get("image_id", "0")).strip()
``

            base = f"{season}_{episode}_{image_id}"
            c = occ.get(base, 0)
            occ[base] = c + 1
            suffix1 = 0
            filename = f"{base}_{suffix1}_0.jpg"

            has_file = (img_root / filename).exists()
            has_bbox = filename in spk

            if not has_file:
                missing_only_names.append(filename)

                detailed_rows.append({
                    "season": season,
                    "episode": episode,
                    "clip": clip,
                    "label": label,
                    "image_id": image_id,
                    "expected_filename": filename,
                    "has_image_file": int(has_file),
                    "has_bbox_in_speaker_json": int(has_bbox),
                    "text": text[:200] 
                })

    # 저장
    out_tsv = Path(args.out_tsv)
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_tsv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f, delimiter="\t",
            fieldnames=["season","episode","clip","label","image_id",
                        "expected_filename","has_image_file","has_bbox_in_speaker_json","text"]
        )
        w.writeheader()
        for r in detailed_rows:
            w.writerow(r)

    if args.out_txt:
        Path(args.out_txt).write_text("\n".join(missing_only_names), encoding="utf-8")

    print(f"[OK] missing count = {len(detailed_rows)}")
    print(f"[OK] saved detailed TSV -> {out_tsv}")
    if args.out_txt:
        print(f"[OK] saved filename list -> {args.out_txt}")

if __name__ == "__main__":
    main()
