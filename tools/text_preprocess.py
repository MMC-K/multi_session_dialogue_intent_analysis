
import argparse, json, csv
from pathlib import Path

def iter_dialogs(data):
    for dlg in data:
        topic = dlg.get("id")
        dialog = dlg.get("dialog", [])
        yield topic, dialog

def _extract_bbox_xywh_from_info(binfo: dict):
    if not binfo or not isinstance(binfo, dict):
        return None
    for _, obj in binfo.items():
        if not isinstance(obj, dict):
            continue
        if "bbox_xywh" in obj and isinstance(obj["bbox_xywh"], (list, tuple)) and len(obj["bbox_xywh"]) == 4:
            return obj["bbox_xywh"]
        if "bbox_xywh_norm" in obj and "image_wh" in obj:
            nx, ny, nw, nh = obj["bbox_xywh_norm"]
            W, H = obj["image_wh"]
            return [float(nx) * float(W), float(ny) * float(H), float(nw) * float(W), float(nh) * float(H)]
    return None

def dialog_has_any_image_without_bbox(dialog) -> bool:
    for turn in dialog:
        if turn.get("msg_type") != "image":
            continue
        msg = turn.get("msg") or {}
        images = msg.get("images") or []
        for im in images:
            binfo = im.get("bbox_info") or {}
            if _extract_bbox_xywh_from_info(binfo) is None:
                return True
    return False

def _latest_image_id_from_images(images):
    if not images:
        return 0
    f_name = images[0].get("f_name")
    return f_name if f_name else 0

def _collect_text_turns_and_images(dialog):

    latest_image_id = 0
    text_turns = []
    image_ids_at_turn = []

    for turn in dialog:
        mtype = turn.get("msg_type")
        msg = turn.get("msg", {}) or {}

        if mtype == "image":
            images = msg.get("images") or []
            if images:
                latest_image_id = _latest_image_id_from_images(images)
            continue

        if mtype == "text":
            spk = turn.get("speaker")
            text = (msg.get("text") or "").strip()
            text_turns.append((spk, text, turn))
            image_ids_at_turn.append(latest_image_id)

    return text_turns, image_ids_at_turn

def _windows_ending_with_user(text_turns, image_ids_at_turn, max_len):

    rows_spec = []  
    n = len(text_turns)
    for i in range(n):
        spk_i, _, turn_i = text_turns[i]
        if spk_i != "user":
            continue
        start = max(0, i - (max_len - 1))
        lines = []
        for j in range(start, i + 1):
            spk_j, text_j, _ = text_turns[j]
            lines.append((spk_j, text_j))
        label_turn = turn_i 
        image_id = image_ids_at_turn[i] if i < len(image_ids_at_turn) else 0
        rows_spec.append((lines, label_turn, image_id))
    return rows_spec

def build_rows_user_only(data_json):
    rows, kept, excl = [], 0, 0
    for topic, dialog in iter_dialogs(data_json):
        if dialog_has_any_image_without_bbox(dialog):
            excl += 1; continue
        season, episode = "KOM", topic
        text_turns, image_ids_at_turn = _collect_text_turns_and_images(dialog)

        clip = 0
        for i, (spk, text, turn) in enumerate(text_turns):
            if spk != "user":
                continue
            ann = (turn.get("msg") or {}).get("annotation") or {}
            label = (ann.get("intent") or "UNK").strip() or "UNK"
            image_id = image_ids_at_turn[i] if i < len(image_ids_at_turn) else 0
            rows.append([season, episode, clip, text, label, image_id])
            clip += 1
        kept += 1
    return rows, kept, excl

def _windows_ending_with_user_sep(text_turns, image_ids_at_turn, max_len):
    rows_spec = [] 
    n = len(text_turns)
    for i in range(n):
        spk_i, _, turn_i = text_turns[i]
        if spk_i != "user":
            continue
            
        start = max(0, i - (max_len - 1))
        lines = []
        for j in range(start, i + 1):
            spk_j, text_j, _ = text_turns[j]
            lines.append((spk_j, text_j))
        label_turn = turn_i  
        image_id = image_ids_at_turn[i] if i < len(image_ids_at_turn) else 0
        rows_spec.append((lines, label_turn, image_id))
    return rows_spec

def build_2rows(data_json):
    rows, kept, excl = [], 0, 0
    for topic, dialog in iter_dialogs(data_json):
        if dialog_has_any_image_without_bbox(dialog):
            excl += 1; continue
        season, episode = "KOM", topic
        text_turns, image_ids_at_turn = _collect_text_turns_and_images(dialog)

        clip = 0
        for lines, label_turn, image_id in _windows_ending_with_user_sep(text_turns, image_ids_at_turn, 2):
            ann = (label_turn.get("msg") or {}).get("annotation") or {}
            label = (ann.get("intent") or "UNK").strip() or "UNK"
            count = 0
            text_a = ""
            text_b = None
            for spk, txt in lines :
                if len(lines) == 1:
                    text_a = txt
                    break 
                count += 1  
                if count == 1 : 
                    text_a = txt
                elif count == 2 : 
                    text_b = txt 
                else : 
                    print("why there's more than two?")
            rows.append([season, episode, clip, text_a, label, image_id, text_b])
            clip += 1
        kept += 1
    return rows, kept, excl


def build_rows_windowed(data_json, max_len):
    rows, kept, excl = [], 0, 0
    for topic, dialog in iter_dialogs(data_json):
        if dialog_has_any_image_without_bbox(dialog):
            excl += 1; continue

        season, episode = "KOM", topic
        text_turns, image_ids_at_turn = _collect_text_turns_and_images(dialog)

        clip = 0
        for lines, label_turn, image_id in _windows_ending_with_user(text_turns, image_ids_at_turn, max_len):
            ann = (label_turn.get("msg") or {}).get("annotation") or {}
            label = (ann.get("intent") or "UNK").strip() or "UNK"
            text_out = "\n".join([f"{spk.upper()} : {txt}" for spk, txt in lines]).strip()
            rows.append([season, episode, clip, text_out, label, image_id])
            clip += 1
        kept += 1

    return rows, kept, excl

def write_tsv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", quotechar='"')
        w.writerow(["season","episode","clip","text","label","image_id", "text_b"]) # row_f 를 처리하는 경우 제외하고는 text_b 빼기
        w.writerows(rows)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_json", required=True, help="JSON(list) 파일 경로")
    ap.add_argument("--out_dir", required=True, help="TSV 출력 폴더")
    args = ap.parse_args()

    data = json.loads(Path(args.input_json).read_text(encoding="utf-8"))

    # # USER 단독, 2-발화(최대), 4-발화(최대)
    # rows_user, kept_u, excl_u = build_rows_user_only(data)
    # rows_pair, kept_p, excl_p = build_rows_windowed(data, max_len=2)
    # rows_quad, kept_q, excl_q = build_rows_windowed(data, max_len=4)
    rows_f, kept_f, excl_f = build_2rows(data)

    # out_user = Path(args.out_dir) / "train_user.tsv"
    # out_pair = Path(args.out_dir) / "train_pair.tsv"
    # out_quad = Path(args.out_dir) / "train_quad.tsv"
    out_f = Path(args.out_dir) / "train_f.tsv"

    # write_tsv(out_user, rows_user)
    # write_tsv(out_pair, rows_pair)
    # write_tsv(out_quad, rows_quad)
    write_tsv(out_f, rows_f)

    # print(f"[OK] saved {len(rows_user)} rows -> {out_user.name} | kept dialogs={kept_u}, excluded dialogs={excl_u}")
    # print(f"[OK] saved {len(rows_pair)} rows -> {out_pair.name} | kept dialogs={kept_p}, excluded dialogs={excl_p}")
    # print(f"[OK] saved {len(rows_quad)} rows -> {out_quad.name} | kept dialogs={kept_q}, excluded dialogs={excl_q}")
    print(f"[OK] saved {len(rows_f)} rows -> {out_f.name} | kept dialogs={kept_f}, excluded dialogs={excl_f}")

if __name__ == "__main__":
    main()
