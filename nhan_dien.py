# Nhan dien bang ONNX Runtime (chi can CPU, khong can PyTorch), cho ban web dua len mang.
# Trong thu muc XLa_deploy file nay duoc doi ten thanh nhan_dien.py

import glob
import os

import cv2
import numpy as np
import onnxruntime as ort

from nhan_dien_chung import GOC, NhanDienChung, nms


def mo(ten):
    """Mo model. File lon duoc chia thanh .part1, .part2... (GitHub web chi nhan file < 25MB) nen ghep lai."""
    path = os.path.join(GOC, "models", ten)
    phan = sorted(glob.glob(path + ".part*"))
    du_lieu = b"".join(open(p, "rb").read() for p in phan) if phan else open(path, "rb").read()
    tuy_chon = ort.SessionOptions()
    tuy_chon.intra_op_num_threads = min(4, os.cpu_count() or 1)
    return ort.InferenceSession(du_lieu, tuy_chon, providers=["CPUExecutionProvider"])


class NhanDien(NhanDienChung):
    CO_QUET = 640      # may chu mien phi chi co CPU nen quet camera o co nho hon cho nhanh

    def nap(self):
        self.bo_do, self.phan_loai = mo("bo_do.onnx"), mo("hoa_v2.onnx")

    def do(self, anh):
        """Tra ve khung (x1, y1, x2, y2), do tin cay, so thu tu nhan cua cac vat the"""
        # thu anh ve co_do va dem vien cho chia het 32, giong Ultralytics
        H, W = anh.shape[:2]
        s = min(self.co_do / H, self.co_do / W)
        w, h = round(W * s), round(H * s)
        dx, dy = (-w % 32) / 2, (-h % 32) / 2
        x = cv2.resize(anh, (w, h), interpolation=cv2.INTER_LINEAR) if (w, h) != (W, H) else anh
        tren, trai = round(dy - 0.1), round(dx - 0.1)
        x = cv2.copyMakeBorder(x, tren, round(dy + 0.1), trai, round(dx + 0.1), cv2.BORDER_CONSTANT, value=(114, 114, 114))
        x = x[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255

        p = self.bo_do.run(None, {self.bo_do.get_inputs()[0].name: x})[0][0].T     # moi dong: cx cy w h + diem tung nhan
        lop, diem = p[:, 4:].argmax(1), p[:, 4:].max(1)
        giu = diem > self.nguong_hoa
        p, lop, diem = p[giu, :4], lop[giu], diem[giu]
        khung = np.concatenate([p[:, :2] - p[:, 2:] / 2, p[:, :2] + p[:, 2:] / 2], 1)
        giu = nms(khung + lop[:, None] * 7680.0, diem, 0.5)[:300]                   # loc trung rieng tung nhan
        khung = (khung[giu] - [trai, tren, trai, tren]) / s
        khung[:, [0, 2]] = khung[:, [0, 2]].clip(0, W)
        khung[:, [1, 3]] = khung[:, [1, 3]].clip(0, H)
        return khung.astype(np.float32), diem[giu], lop[giu]

    def xac_suat(self, ds_cat):
        x = np.stack(ds_cat).astype(np.float32)
        return self.phan_loai.run(None, {self.phan_loai.get_inputs()[0].name: x})[0]
