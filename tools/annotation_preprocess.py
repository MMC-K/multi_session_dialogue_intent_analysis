import argparse, json, csv
from pathlib import Path
from PIL import Image
import io
from urllib.request import urlopen 

def extract_first_bbox_xywh(binfo: dict):
    
    if not binfo or not isinstance(binfo, dict):
        return None
    for _, obj in binfo.items():
        if not isinstance(obj, dict):
            continue
        if "bbox_xywh" in obj and isinstance(obj["bbox_xywh"], (list, tuple)) and len(obj["bbox_xywh"]) == 4:
            x, y, w, h = obj["bbox_xywh"]
            return [float(x), float(y), float(w), float(h)]
        if "bbox_xywh_norm" in obj and "image_wh" in obj:
            nx, ny, nw, nh = obj["bbox_xywh_norm"]
            W, H = obj["image_wh"]
            return [float(nx)*float(W), float(ny)*float(H), float(nw)*float(W), float(nh)*float(H)]
    return None

def xywh_to_xyxy(xywh):
    x, y, w, h = xywh
    return [float(x), float(y), float(x+w), float(y+h)]

def find_src_image(img_root: Path, f_name: str):
    
    p_png = img_root / f"{f_name}.png"
    p_jpg = img_root / f"{f_name}.jpg"
    if p_png.exists():
        return p_png
    if p_jpg.exists():
        return p_jpg
    return None

def save_as_jpg(src_path: Path, dst_path: Path):
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_path) as im:
        if im.mode != "RGB":
            im = im.convert("RGB")
        im.save(dst_path, format="JPEG", quality=95)

def save_url_as_jpg(src_url: str, dst_path: Path):  
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(src_url) as resp:
        data = resp.read()
    with Image.open(io.BytesIO(data)) as im:
        if im.mode != "RGB":
            im = im.convert("RGB")
        im.save(dst_path, format="JPEG", quality=95)

def index_bboxes_from_json(input_json: Path):
    
    data = json.loads(input_json.read_text(encoding="utf-8"))
    fmap = {}  # f_name -> [x1,y1,x2,y2,1.0]
    f2url = {} 
    for dlg in data:
        for turn in dlg.get("dialog", []) or []:
            if turn.get("msg_type") != "image":
                continue
            msg = turn.get("msg") or {}
            for im in (msg.get("images") or []):
                f = im.get("f_name")
                if not f:
                    continue
                if f not in f2url and im.get("src"):      
                    f2url[f] = im.get("src")
                if f in fmap:
                    continue
                binfo = im.get("bbox_info") or {}
                xywh = extract_first_bbox_xywh(binfo)
                if not xywh:
                    continue 
                fmap[f] = xywh_to_xyxy(xywh) + [1.0]
    return fmap, f2url 

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_json", required=True, help="JSON(list) - bbox 인덱싱용")
    ap.add_argument("--tsv", required=True, help="TSV 경로 (season,episode,clip,text,label,image_id)")
    ap.add_argument("--img_root", required=True, help="원본 이미지 루트")
    ap.add_argument("--out_json", required=True, help="speaker_annotation.json 출력 경로")
    ap.add_argument("--out_img_dir", required=True, help="새 이름으로 저장할 IMG 디렉토리")
    args = ap.parse_args()

    input_json = Path(args.input_json)
    img_root = Path(args.img_root)
    out_img_dir = Path(args.out_img_dir)
    out_img_dir.mkdir(parents=True, exist_ok=True)

    f2bbox, f2url = index_bboxes_from_json(input_json) 

    speaker = {}              
    counter = {}             
    total_copied = 0
    non_img=0
    with open(args.tsv, "r", encoding="utf-8") as f:
        r = csv.DictReader(f, delimiter="\t")
        for row in r:
            season  = row.get("season", "KOM")
            episode = row.get("episode", "")
            image_id_raw = row.get("image_id", "0")
            image_id = str(image_id_raw).strip()
            if image_id in ("", "0"):
                base_key = f"{season}_{episode}_0"
                new_name = f"{base_key}_0_0.jpg"  
                if (out_img_dir / new_name).exists():
                    speaker[new_name] = {"id": 0, "bbox": [0.0, 0.0, 224.0, 224.0, 1.0]}
                continue
            if str(image_id_raw).strip() in ("", "0"):
                continue

            image_id = str(image_id_raw).strip()
            base_key = f"{season}_{episode}_{image_id}"

            bbox = f2bbox.get(image_id)
            src_url = f2url.get(image_id)
            if bbox is None:
                if not src_url:
                    non_img += 1
                    continue
                try:
                    with urlopen(src_url) as resp:
                        data = resp.read()
                    with Image.open(io.BytesIO(data)) as im:
                        w, h = im.size
                    bbox = [0.0, 0.0, float(w), float(h), 1.0]
                except Exception:
                    non_img += 1
                    continue

            occ = counter.get(base_key, 0)
            suffix1 = 0
            suffix2 = 0
            counter[base_key] = occ + 1

            new_name = f"{base_key}_{suffix1}_{suffix2}.jpg"
            dst = out_img_dir / new_name

            if dst.exists():
                speaker[new_name] = {"id": 0, "bbox": bbox} 
                total_copied += 1   
                continue

            try:
                save_url_as_jpg(src_url, dst) 
            except Exception:
                total_skipped_nosrc += 1
                continue

            speaker[new_name] = {"id": 0, "bbox": bbox}
            total_copied += 1

    Path(args.out_json).write_text(json.dumps(speaker, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] speaker_annotation: {len(speaker)} entries | saved {total_copied} images to {out_img_dir}")
    print(non_img)
if __name__ == "__main__":
    main()
