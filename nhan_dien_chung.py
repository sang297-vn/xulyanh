# Phan xu ly chung cua viec nhan dien, khong phu thuoc PyTorch hay ONNX:
#   1. bo do (YOLO-World) khoanh vung hoa va cac vat the khac      -> ham do()
#   2. model phan loai (MobileNetV2) cho biet la loai hoa nao      -> ham xac_suat()
# Hai ham do() va xac_suat() nam trong nhan_dien.py (PyTorch) va nhan_dien_onnx.py (ban dua len mang).

import json
import os

import cv2
import numpy as np

GOC = os.path.dirname(os.path.abspath(__file__))
CAY = ("cây", "lá cây", "chậu cây")


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    giao = max(0, x2 - x1) * max(0, y2 - y1)
    return giao / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - giao + 1e-6)


def bo_trung(kq):
    """Hai khung cung loai nam chong len nhau (ca cay va bong hoa cua no) thi chi giu mot:
    uu tien khung chac chan, sau do la khung lon."""
    def dt(k):
        return (k[2] - k[0]) * (k[3] - k[1])

    giu = []
    for o in sorted(kq, key=lambda o: (o["loai"] == "chua_chac", -dt(o["khung"]))):
        a = o["khung"]
        for g in giu:
            b = g["khung"]
            chung = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
            cung_loai = g["ten"] == o["ten"] and chung > 0.6 * min(dt(a), dt(b))
            # doan chua chac nam trong khung hoa da chac thi bo, tranh hai ten khac nhau tren mot cay
            thua = g["loai"] == "hoa" and o["loai"] == "chua_chac" and chung > 0.6 * dt(a)
            if cung_loai or thua:
                break
        else:
            giu.append(o)
    return giu


def nms(khung, diem, nguong):
    """Bo cac khung chong nhau, giu khung diem cao. Tra ve vi tri cac khung duoc giu."""
    dt = (khung[:, 2] - khung[:, 0]) * (khung[:, 3] - khung[:, 1])
    con, giu = np.argsort(-diem, kind="stable"), []
    while len(con):
        i, con = con[0], con[1:]
        giu.append(int(i))
        rong = np.minimum(khung[i, 2], khung[con, 2]) - np.maximum(khung[i, 0], khung[con, 0])
        cao = np.minimum(khung[i, 3], khung[con, 3]) - np.maximum(khung[i, 1], khung[con, 1])
        chung = np.maximum(0, rong) * np.maximum(0, cao)
        con = con[chung / (dt[i] + dt[con] - chung + 1e-9) <= nguong]
    return giu


class NhanDienChung:
    def __init__(self, nguong_hoa=0.02, nguong_vat=0.40, co_do=960, nguong_yeu=0.98):
        self.ten_vat = json.load(open(os.path.join(GOC, "models/bo_do_ten.json"), encoding="utf-8"))
        cau_hinh = json.load(open(os.path.join(GOC, "models/hoa_v2.json")))
        self.ten_hoa, self.nguong, self.co = cau_hinh["ten"], cau_hinh["nguong"], cau_hinh["kich_thuoc"]
        self.khac = self.ten_hoa.index("khac")
        self.nguong_hoa, self.nguong_vat, self.co_do = nguong_hoa, nguong_vat, co_do
        self.nguong_yeu = nguong_yeu     # vung bo do khong chac la hoa thi model phan loai phai chac hon
        self.truoc = []                  # cac bong hoa o khung hinh truoc, de lam muot ket qua
        self.nap()

    def cat(self, anh, k):
        """Cat vung hoa giong het luc chuan bi du lieu train (rong them 10%, dem vuong)."""
        H, W = anh.shape[:2]
        x1, y1, x2, y2 = k
        dx, dy = (x2 - x1) * 0.10, (y2 - y1) * 0.10
        c = anh[int(max(0, y1 - dy)):int(min(H, y2 + dy)), int(max(0, x1 - dx)):int(min(W, x2 + dx))]
        h, w = c.shape[:2]
        s = self.co / max(h, w)
        c = cv2.resize(c, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
        h, w = c.shape[:2]
        ra = np.full((self.co, self.co, 3), 114, np.uint8)
        t, l = (self.co - h) // 2, (self.co - w) // 2
        ra[t:t + h, l:l + w] = c
        return cv2.cvtColor(ra, cv2.COLOR_BGR2RGB)

    def __call__(self, anh, lien_tuc=False):
        """Tra ve list dict: khung, loai ('hoa' / 'chua_chac' / 'hoa_la' / 'vat'), ten, diem"""
        khung, diem, so_lop = self.do(anh)
        ten = [self.ten_vat[int(c)] for c in so_lop]
        kq = []

        # vat the khac
        for i, t in enumerate(ten):
            if t != "hoa" and diem[i] >= self.nguong_vat:
                kq.append({"khung": khung[i], "loai": "vat", "ten": t, "diem": float(diem[i])})

        # hoa: gop cac khung trung nhau, roi dua sang model phan loai
        # bo do hay goi cum hoa nho la "cay" / "la cay", nen dua ca cac vung do cho model phan loai xem
        hoa = [i for i, t in enumerate(ten) if t == "hoa" or t in CAY]
        if hoa:
            hoa = [hoa[j] for j in nms(khung[hoa], diem[hoa], 0.5)][:8]
            P = self.xac_suat([self.cat(anh, khung[i]) for i in hoa])
        moi = []
        for n, i in enumerate(hoa):
            k, p, so_lan = khung[i], P[n], 1
            if lien_tuc and self.truoc:
                # cung mot bong hoa o khung hinh truoc -> lay trung binh, chu tren man hinh do nhay
                cu = max(self.truoc, key=lambda d: iou(d["khung"], k))
                if iou(cu["khung"], k) > 0.4:
                    p, so_lan = 0.7 * cu["p"] + 0.3 * p, cu["so_lan"] + 1
            moi.append({"khung": k, "p": p, "so_lan": so_lan})
            j = int(p.argmax())
            chac = ten[i] == "hoa" and diem[i] >= 0.10
            if j != self.khac and p[j] >= (self.nguong if chac else max(self.nguong, self.nguong_yeu)):
                kq.append({"khung": k, "loai": "hoa", "ten": self.ten_hoa[j], "diem": float(p[j])})
            elif j != self.khac and p[j] >= 0.6:
                kq.append({"khung": k, "loai": "chua_chac", "ten": self.ten_hoa[j], "diem": float(p[j])})
            elif diem[i] >= 0.25 and ten[i] == "hoa":
                kq.append({"khung": k, "loai": "hoa_la", "ten": "Hoa chưa có trong dữ liệu", "diem": float(diem[i])})
        self.truoc = moi
        return bo_trung(kq)
