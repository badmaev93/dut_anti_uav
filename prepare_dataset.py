from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile
from PIL import Image
import yaml

RAW_DIR = Path("dataset_raw")
OUT_DIR = Path("dataset_yolo")
SPLITS = ("train", "val", "test")
CLASS_MAP = {"UAV": 0}


def convert_split(split: str) -> None:
    zip_path = RAW_DIR / f"{split}.zip"
    img_out = OUT_DIR / "images" / split
    lbl_out = OUT_DIR / "labels" / split
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        xml_map = {}
        img_entries = []
        for name in zf.namelist():
            if name.endswith("/"):
                continue
            p = Path(name)
            if p.parent.name == "xml" and p.suffix.lower() == ".xml":
                xml_map[p.stem] = name
            elif p.parent.name == "img" and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                img_entries.append((p.stem, p.name, name))

        for stem, filename, entry_name in img_entries:
            dst_img = img_out / filename
            with zf.open(entry_name) as src, open(dst_img, "wb") as dst:
                dst.write(src.read())

            lines = []
            xml_entry = xml_map.get(stem)
            if xml_entry:
                root = ET.fromstring(zf.read(xml_entry))
                size = root.find("size")
                w = float(size.findtext("width", "0")) if size is not None else 0.0
                h = float(size.findtext("height", "0")) if size is not None else 0.0
                if w <= 0 or h <= 0:
                    with Image.open(dst_img) as im:
                        w, h = im.size

                for obj in root.findall("object"):
                    cls_name = (obj.findtext("name") or "").strip()
                    if cls_name not in CLASS_MAP:
                        continue
                    box = obj.find("bndbox")
                    if box is None:
                        continue
                    xmin = max(0.0, min(w, float(box.findtext("xmin", "0"))))
                    ymin = max(0.0, min(h, float(box.findtext("ymin", "0"))))
                    xmax = max(0.0, min(w, float(box.findtext("xmax", "0"))))
                    ymax = max(0.0, min(h, float(box.findtext("ymax", "0"))))
                    if xmax <= xmin or ymax <= ymin:
                        continue
                    xc = ((xmin + xmax) / 2.0) / w
                    yc = ((ymin + ymax) / 2.0) / h
                    bw = (xmax - xmin) / w
                    bh = (ymax - ymin) / h
                    lines.append(f"{CLASS_MAP[cls_name]} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

            (lbl_out / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")


def write_yaml() -> None:
    cfg = {
        "path": OUT_DIR.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "UAV"},
    }
    Path("dut_anti_uav.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )


def main() -> None:
    for split in SPLITS:
        convert_split(split)
    write_yaml()


if __name__ == "__main__":
    main()
