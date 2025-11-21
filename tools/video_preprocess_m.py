
import argparse, json, csv, pickle
from pathlib import Path
from tqdm import tqdm
import numpy as np

def ensure_1x256(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape[1] < 256:
        z = np.zeros((1,256), dtype=np.float32)
        z[:, :arr.shape[1]] = arr.astype(np.float32)
        return z
    return arr[:, :256].astype(np.float32)

def clip_init(model_name="ViT-B-32", pretrained="openai", device="cuda"):
    import open_clip, torch
    model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained, device=device)
    model.eval()
    return model, preprocess, torch.device(device), torch

def clip_encode_1x256(bundle, img_path: Path, roi_xyxy_score=None) -> np.ndarray:
    from PIL import Image
    model, preprocess, device, torch = bundle
    img = Image.open(img_path).convert("RGB")
    if roi_xyxy_score:
        x1,y1,x2,y2,_ = roi_xyxy_score
        x1 = max(0, int(x1)); y1 = max(0, int(y1))
        x2 = max(x1+1, int(x2)); y2 = max(y1+1, int(y2))
        img = img.crop((x1,y1,x2,y2))
    x = preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():
        feat = model.encode_image(x)
        feat = feat / feat.norm(dim=-1, keepdim=True)
    return ensure_1x256(feat.detach().float().cpu().numpy())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", required=True, help="TSV 경로 (season,episode,clip,text,label,image_id)")
    ap.add_argument("--speaker_json", required=True, help="speaker_annotation.json")
    ap.add_argument("--img_root", required=True, help="IMG 저장 디렉토리")
    ap.add_argument("--out_pkl", required=True, help="출력 pkl 경로")
    ap.add_argument("--frames", type=int, default=3, help="프레임 반복 길이 (<=180)")
    ap.add_argument("--clip_model", default="ViT-B-32")
    ap.add_argument("--clip_pretrained", default="openai")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    T = min(max(1, args.frames), 180)
    img_root = Path(args.img_root)
    spk = json.loads(Path(args.speaker_json).read_text(encoding="utf-8"))  
    
    occ_counter = {}

    
    bundle = clip_init(args.clip_model, args.clip_pretrained, args.device)

    feats = {}
    total_kept = 0
    total_rows = 0
    skipped_noimg = 0
    skipped_missingfile = 0
    skipped_nobbox = 0

    with open(args.tsv, "r", encoding="utf-8") as f:
        r = csv.DictReader(f, delimiter="\t")
        for row in tqdm(r, desc="rows"):
            total_rows += 1
            season  = row.get("season", "KOM")
            episode = row.get("episode", "")
            clip_idx = row.get("clip", "")
            image_id = str(row.get("image_id", "0")).strip()



            base = f"{season}_{episode}_{image_id}"
            occ = occ_counter.get(base, 0)
            suffix1 = 0
            suffix2 = 0
            occ_counter[base] = occ + 1

            filename = f"{base}_{suffix1}_{suffix2}.jpg"
            img_path = img_root / filename

            if not img_path.exists():
                skipped_missingfile += 1
                continue

            bbox = (spk.get(filename) or {}).get("bbox")
            if not bbox:
                skipped_nobbox += 1
                continue

            try:
                frame = clip_encode_1x256(bundle, img_path, bbox)
            except Exception:
                continue

            key = f"{season}_{episode}_{clip_idx}"
            feats[key] = [frame for _ in range(T)]
            total_kept += 1

    Path(args.out_pkl).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_pkl, "wb") as f:
        pickle.dump(feats, f)

    print(f"[OK] video pkl saved: {args.out_pkl}")
    print(f"  items={len(feats)} | kept={total_kept} | T={T}")
    print(f"  skipped: no_image={skipped_noimg}, file_missing={skipped_missingfile}, no_bbox={skipped_nobbox}")

if __name__ == "__main__":
    main()
