# Quet webcam lien tuc: khoanh vung hoa, hien ten loai va luong nuoc can tuoi
#
#   .venv_webcam/bin/python webcam.py                 -> webcam
#   .venv_webcam/bin/python webcam.py --camera 1      -> camera khac
#   .venv_webcam/bin/python webcam.py --anh anh.jpg   -> thu voi 1 anh, luu ra ket_qua.jpg
#
# Phim: q / ESC thoat | c doi camera | + / - doi co chau | v an/hien vat the khac | s luu anh

import argparse
import os
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from nhan_dien_chung import GOC
from tuoi_nuoc import TUOI, goi_y_tuoi

XANH, CAM, XAM = (47, 158, 68), (232, 119, 34), (110, 118, 130)      # RGB
FONT = next((f for f in ["/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
                         "/System/Library/Fonts/Supplemental/Arial.ttf",
                         "C:/Windows/Fonts/arial.ttf",
                         os.path.join(GOC, "phong_chu/DejaVuSans.ttf")] if os.path.exists(f)), None)


def font(co):
    return ImageFont.truetype(FONT, co) if FONT else ImageFont.load_default()


def ve(anh, kq, chau, hien_vat=True, fps=None):
    """Ve khung va chu tieng Viet (OpenCV khong viet duoc dau nen dung PIL)."""
    im = Image.fromarray(cv2.cvtColor(anh, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(im, "RGBA")
    W, H = im.size
    co = max(13, round(min(W, H) / 38))
    to, nho = font(co + 3), font(co)
    # ve vat the truoc, hoa sau de nhan hoa nam tren cung
    for o in sorted(kq, key=lambda o: ["vat", "hoa_la", "chua_chac", "hoa"].index(o["loai"])):
        x1, y1, x2, y2 = [int(v) for v in o["khung"]]
        if o["loai"] == "vat":
            if not hien_vat:
                continue
            mau, day, dong = XAM, 1, [("Không phải hoa (%s)" % o["ten"], nho)]
        elif o["loai"] == "hoa_la":
            mau, day, dong = CAM, 2, [(o["ten"], nho)]
        elif o["loai"] == "chua_chac":
            mau, day, dong = CAM, 2, [("Có thể là %s, đưa lại gần hơn" % TUOI[o["ten"]][0].lower(), nho)]
        else:
            viet, nuoc, cach = goi_y_tuoi(o["ten"], chau)
            mau, day = XANH, 3
            dong = [("%s  %d%%" % (viet, o["diem"] * 100), to), (o["ten"], nho)]
            dong += [(s, nho) for s in (nuoc, cach) if s]
        d.rectangle([x1, y1, x2, y2], outline=mau, width=day)
        rong = max(d.textlength(s, font=f) for s, f in dong) + 12
        cao = sum(f.size + 5 for _, f in dong) + 6
        x = max(0, min(x1, W - rong))
        y = y1 - cao if y1 - cao >= 0 else max(0, min(y1, H - cao))
        d.rectangle([x, y, x + rong, y + cao], fill=mau + (225,))
        y += 3
        for s, f in dong:
            d.text((x + 6, y), s, font=f, fill="white")
            y += f.size + 5
    if fps is not None:
        chu = "%.0f khung/giây | chậu %d cm (+/-) | c: đổi camera | v: vật thể | s: lưu | q: thoát" % (fps, chau)
        d.rectangle([0, H - co - 12, W, H], fill=(0, 0, 0, 150))
        d.text((8, H - co - 9), chu, font=nho, fill="white")
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def mo_camera(so):
    cam = cv2.VideoCapture(so)
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    for _ in range(20):                       # may can mot luc de bat camera
        if cam.isOpened() and cam.read()[0]:
            return cam
        time.sleep(0.1)
    cam.release()
    return None


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--camera", type=int, default=0)
    a.add_argument("--chau", type=int, default=20, help="duong kinh chau (cm)")
    a.add_argument("--anh", help="nhan dien 1 anh thay vi webcam")
    a = a.parse_args()

    if a.anh:
        anh = cv2.imread(a.anh)
        if anh is None:
            raise SystemExit("Khong doc duoc anh: " + a.anh)
        from nhan_dien import NhanDien
        kq = NhanDien()(anh)
        for o in kq:
            print(o["loai"], "|", o["ten"], "| %.2f" % o["diem"])
        cv2.imwrite("ket_qua.jpg", ve(anh, kq, a.chau))
        print("Da luu ket_qua.jpg")
        return

    cam = mo_camera(a.camera)
    if cam is None:
        raise SystemExit("Khong mo duoc camera %d. Vao System Settings > Privacy & Security > Camera, "
                         "bat quyen cho ung dung dang chay (Terminal / VS Code), roi chay lai." % a.camera)
    from nhan_dien import NhanDien
    nd = NhanDien()
    so, chau, hien_vat, fps = a.camera, a.chau, True, 0.0
    cua_so = "Nhan dien hoa va luong nuoc tuoi"
    while True:
        t = time.time()
        ok, anh = cam.read()
        if not ok:
            print("Mat tin hieu camera")
            break
        hinh = ve(anh, nd(anh, lien_tuc=True), chau, hien_vat, fps)
        cv2.imshow(cua_so, hinh)
        fps = 0.9 * fps + 0.1 / max(1e-3, time.time() - t)
        p = cv2.waitKey(1) & 0xFF
        if p in (ord("q"), 27) or cv2.getWindowProperty(cua_so, cv2.WND_PROP_VISIBLE) < 1:
            break
        elif p in (ord("+"), ord("=")):
            chau = min(60, chau + 2)
        elif p == ord("-"):
            chau = max(8, chau - 2)
        elif p == ord("v"):
            hien_vat = not hien_vat
        elif p == ord("s"):
            os.makedirs(os.path.join(GOC, "anh_luu"), exist_ok=True)
            f = os.path.join(GOC, "anh_luu", time.strftime("%Y%m%d_%H%M%S.jpg"))
            cv2.imwrite(f, hinh)
            print("Da luu", f)
        elif p == ord("c"):
            cam.release()
            moi = mo_camera(so + 1)
            so = so + 1 if moi else 0
            cam = moi or mo_camera(0)
            if cam is None:
                break
    if cam:
        cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
