#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Python 3.10+, numpy, pandas, scikit-learn 1.6.

Chạy dữ liệu thật:
    python phan_tich.py --vao ./du_lieu --ra ./ket_qua.json

Chạy dữ liệu giả và toàn bộ tự kiểm:
    python phan_tich.py --thu --ra ./ket_qua_thu.json

Chỉ sử dụng các tệp NPZ từ nguồn đáng tin cậy.
"""

import os

# Giới hạn luồng của các thư viện tính toán trước khi import numpy.
for bien in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[bien] = "1"

import argparse
import json
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)


B = 2000
SEED = 0
SO_NHAN = 4
NGUONG_LOP = 20
EPS_TI_LE = 1e-4

BAT_BUOC = ("dd_ho.npz", "dd_boosting.npz", "vo_ho.csv")
TUY_CHON = ("diem_doan.csv", "tieng.npz")
KHOA_DOI_CHIEU = ("y", "uid", "attack_id", "filename", "luot")

NAN = float("nan")


# ============================================================
# Đọc và kiểm tra dữ liệu
# ============================================================

def tim_tep(thu_muc):
    thu_muc = Path(thu_muc).expanduser().resolve()

    if not thu_muc.is_dir():
        raise NotADirectoryError(str(thu_muc))

    can_tim = set(BAT_BUOC + TUY_CHON)
    ket_qua = {}
    da_tham = set()

    def loi_walk(exc):
        raise exc

    for root, dirs, files in os.walk(
        thu_muc,
        topdown=True,
        followlinks=True,
        onerror=loi_walk,
    ):
        st = os.stat(root)

        if st.st_ino:
            key = (st.st_dev, st.st_ino)
        else:
            key = os.path.normcase(os.path.realpath(root))

        # Tránh vòng lặp liên kết và duyệt lại cùng thư mục.
        if key in da_tham:
            dirs[:] = []
            continue

        da_tham.add(key)
        dirs.sort()
        files.sort()

        for ten in files:
            if ten not in can_tim:
                continue

            p = Path(root) / ten

            if ten in ket_qua:
                if not os.path.samefile(ket_qua[ten], p):
                    raise ValueError(
                        f"Có nhiều tệp khác nhau cùng tên {ten}: "
                        f"{ket_qua[ten]} và {p}"
                    )
            else:
                ket_qua[ten] = p

    thieu = [ten for ten in BAT_BUOC if ten not in ket_qua]

    if thieu:
        raise FileNotFoundError("Thiếu tệp: " + ", ".join(thieu))

    return ket_qua


def doc_mang(z, ten, n=None):
    if ten not in z.files:
        raise ValueError(f"Thiếu mảng {ten} trong {z.files}")

    a = np.asarray(z[ten])

    if a.ndim != 1:
        raise ValueError(f"{ten} phải là mảng một chiều, nhận {a.shape}")

    if n is not None and len(a) != n:
        raise ValueError(
            f"{ten} có {len(a)} dòng, cần đúng {n} dòng"
        )

    return a


def kiem_thieu(a, ten):
    if np.any(pd.isna(a)):
        raise ValueError(f"{ten} chứa giá trị thiếu")

    if a.dtype.kind in "OUS":
        s = np.asarray(a, dtype=str)
        if np.any(np.char.strip(s) == ""):
            raise ValueError(f"{ten} chứa chuỗi rỗng")


def chuoi_id(a):
    a = np.asarray(a)

    if a.dtype.kind == "S":
        return np.char.decode(a, "utf-8")

    if a.dtype.kind == "O":
        return np.asarray([
            v.decode("utf-8") if isinstance(v, bytes) else str(v)
            for v in a
        ])

    return a.astype(str)


def ma_hoa(a):
    ma, ten = pd.factorize(np.asarray(a), sort=True)

    if np.any(ma < 0):
        raise ValueError("Không thể mã hóa giá trị thiếu")

    return ma.astype(np.intp, copy=False), np.asarray(ten)


def doc_du_lieu(tep):
    # allow_pickle phục vụ các cột chuỗi được lưu dưới dtype=object.
    with (
        np.load(tep["dd_ho.npz"], allow_pickle=True) as h,
        np.load(tep["dd_boosting.npz"], allow_pickle=True) as g,
    ):
        y0 = doc_mang(h, "y")
        n = len(y0)

        if n == 0:
            raise ValueError("Dữ liệu không có lượt nghe")

        cot = {}

        for ten in KHOA_DOI_CHIEU:
            a = y0 if ten == "y" else doc_mang(h, ten, n)
            b = doc_mang(g, ten, n)

            kiem_thieu(a, ten)
            kiem_thieu(b, ten)

            if not np.array_equal(a, b):
                for i, (u, v) in enumerate(zip(a, b)):
                    if u != v:
                        raise ValueError(
                            f"Hai NPZ không trùng cột {ten}, "
                            f"dòng chỉ số {i}: {u!r} != {v!r}"
                        )
                raise ValueError(f"Hai NPZ không trùng cột {ten}")

            cot[ten] = a

        if not np.all(np.isin(y0, [0, 1])):
            raise ValueError("y chỉ được nhận 0 hoặc 1")

        y = y0.astype(np.int8)

        nhom0 = doc_mang(h, "nhom", n)

        if not np.all(np.isin(nhom0, np.arange(10))):
            raise ValueError("nhom phải nhận giá trị nguyên từ 0 đến 9")

        nhom = nhom0.astype(np.int8)

        ds_m = []

        for z, ten in (
            (h, "m_N2"),
            (h, "m_N4"),
            (g, "m_G2"),
            (g, "m_G4"),
        ):
            x = np.asarray(doc_mang(z, ten, n), dtype=np.float64)

            if not np.all(np.isfinite(x)):
                raise ValueError(f"{ten} chứa NaN hoặc vô cực")

            ds_m.append(x)

    aid = chuoi_id(cot["attack_id"])
    fn = chuoi_id(cot["filename"])

    t, ten_t = ma_hoa(aid)
    u, ten_u = ma_hoa(cot["uid"])

    bang = pd.read_csv(
        tep["vo_ho.csv"],
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )

    if not {"attack_id", "ho"}.issubset(bang.columns):
        raise ValueError("vo_ho.csv cần hai cột attack_id và ho")

    bang = bang[["attack_id", "ho"]].drop_duplicates()

    for ten in ("attack_id", "ho"):
        if bang[ten].str.strip().eq("").any():
            raise ValueError(f"vo_ho.csv có giá trị rỗng ở cột {ten}")

    trung = bang["attack_id"].duplicated(keep=False)

    if trung.any():
        mau = bang.loc[trung, "attack_id"].unique()[:10]
        raise ValueError(f"Công cụ thuộc nhiều họ: {mau.tolist()}")

    ban_do = bang.set_index("attack_id")["ho"]
    ho_t = ban_do.reindex(ten_t)

    if ho_t.isna().any():
        thieu = ten_t[ho_t.isna().to_numpy()]
        raise ValueError(
            f"Thiếu họ cho {len(thieu)} công cụ: {thieu[:10].tolist()}"
        )

    ht, ten_h = ma_hoa(ho_t.to_numpy())

    # Mỗi đoạn được xác định đúng bằng cặp (attack_id, filename).
    khoa_doan = pd.MultiIndex.from_arrays([t, fn])
    doan, ten_doan = pd.factorize(khoa_doan, sort=False)

    return {
        "y": y,
        "u": u,
        "t": t,
        "ht": ht,
        "doan": doan.astype(np.intp, copy=False),
        "nhom": nhom,
        "ten_t": ten_t,
        "ten_h": ten_h,
        "so_u": len(ten_u),
        "so_doan": len(ten_doan),
        "m": tuple(ds_m),
    }


# ============================================================
# AUC nhanh với điểm bằng nhau
# ============================================================

def dem(g, w, k):
    return np.bincount(g, weights=w, minlength=k).astype(
        np.float64, copy=False
    )


def chia(a, b):
    a, b = np.broadcast_arrays(
        np.asarray(a, dtype=np.float64),
        np.asarray(b, dtype=np.float64),
    )
    out = np.full(a.shape, np.nan, dtype=np.float64)
    np.divide(a, b, out=out, where=b > 0)
    return out


class CapAUC:
    """
    Sắp các dòng âm một lần cho mỗi mô hình.

    Với từng dòng dương, lưu sẵn vị trí bên trái và bên phải
    của các điểm âm bằng điểm dương trong cùng nhóm.

    Mỗi lần bootstrap chỉ cần tổng tích lũy trọng số âm.
    Điểm bằng nhau đóng góp đúng 1/2 cặp thắng.
    """

    def __init__(self, y, g, k, cac_diem, mask=None):
        self.k = int(k)

        if mask is None:
            mask = np.ones(len(y), dtype=bool)

        self.ip = np.flatnonzero(mask & (y == 1))
        self.inn = np.flatnonzero(mask & (y == 0))

        self.gp = np.asarray(g[self.ip], dtype=np.intp)
        self.gn = np.asarray(g[self.inn], dtype=np.intp)
        self.hang = []

        for x in cac_diem:
            xp = x[self.ip]
            xn = x[self.inn]

            if self.k == 1:
                o = np.argsort(xn, kind="stable")
                am = xn[o]
                duong = xp
            else:
                o = np.lexsort((xn, self.gn))

                # Khóa ghép bảo đảm không so sánh chéo nhóm.
                am = np.rec.fromarrays(
                    (self.gn[o], xn[o]), names="g,x"
                )
                duong = np.rec.fromarrays(
                    (self.gp, xp), names="g,x"
                )

            trai = np.searchsorted(am, duong, side="left")
            phai = np.searchsorted(am, duong, side="right")

            if np.array_equal(trai, phai):
                phai = None

            self.hang.append((o, trai, phai))

    def tinh(self, w):
        wp = w[self.ip]
        wn = w[self.inn]

        p = dem(self.gp, wp, self.k)
        n = dem(self.gn, wn, self.k)

        ket_qua = [p * n]

        if self.k > 1:
            truoc = (np.cumsum(n) - n)[self.gp]
        else:
            truoc = None

        cs = np.empty(len(wn) + 1, dtype=np.float64)
        cs[0] = 0.0

        for o, trai, phai in self.hang:
            np.cumsum(wn[o], out=cs[1:])

            thang = cs[trai]

            if phai is not None:
                thang += cs[phai]
                thang *= 0.5

            if truoc is not None:
                thang -= truoc

            ket_qua.append(dem(self.gp, wp * thang, self.k))

        # Phần tử đầu là số cặp, các phần tử sau là số cặp thắng.
        return tuple(ket_qua)


def auc_diem_thay_doi(y, x, w):
    """
    Dùng cho P4, nơi điểm số thay đổi theo lần bootstrap.
    Gộp các điểm bằng nhau trước khi tính tổng cặp thắng.
    """
    if len(y) == 0:
        return NAN

    o = np.argsort(x, kind="quicksort")
    sx = x[o]
    sw = w[o]

    p = sw * y[o]
    n = sw - p

    if np.any(sx[1:] == sx[:-1]):
        dau = np.r_[0, 1 + np.flatnonzero(sx[1:] != sx[:-1])]
        p = np.add.reduceat(p, dau)
        n = np.add.reduceat(n, dau)

    cn = np.cumsum(n)
    so_cap = p.sum() * cn[-1]

    if so_cap <= 0:
        return NAN

    thang = np.sum(p * (cn - 0.5 * n))
    return float(thang / so_cap)


# ============================================================
# P2 và P3
# ============================================================

def dieu_kien(y, t, k):
    p = np.bincount(t[y == 1], minlength=k)
    n = np.bincount(t[y == 0], minlength=k)
    return (p >= NGUONG_LOP) & (n >= NGUONG_LOP)


def gop_cong_cu(z, f, deu=False):
    """
    z = số cặp, số cặp thắng N2, số cặp thắng N4.

    z chỉ chứa trọng số người.
    f là số lần rút họ của từng công cụ, được nhân đúng một lần.
    """
    d, b, c = z
    hop_le = d > 0

    if deu:
        q = np.zeros_like(d, dtype=np.float64)
        np.divide(f, d, out=q, where=hop_le)
        mau = f[hop_le].sum()
    else:
        q = f
        mau = np.sum(q * d)

    if mau <= 0:
        return np.full(3, np.nan)

    return np.array([
        np.sum(q * b) / mau,
        np.sum(q * c) / mau,
        np.sum(q * (c - b)) / mau,
    ])


class NoiBo:
    def __init__(self, y, t, doan, k, so_doan, m2, m4):
        self.k = k
        self.ok = dieu_kien(y, t, k)
        mask = self.ok[t]

        self.theo_t = CapAUC(y, t, k, (m2, m4), mask)

        dp = np.bincount(
            doan[mask & (y == 1)], minlength=so_doan
        )
        dn = np.bincount(
            doan[mask & (y == 0)], minlength=so_doan
        )

        # Chỉ đoạn có cả hai lớp mới chứa cặp cần trừ.
        hon_hop = (dp > 0) & (dn > 0)
        self.theo_d = None
        self.dt = None

        if np.any(hon_hop):
            chon = mask & hon_hop[doan]

            ma = np.full(so_doan, -1, dtype=np.intp)
            kd = int(hon_hop.sum())
            ma[hon_hop] = np.arange(kd)

            d = ma[doan]
            self.dt = np.empty(kd, dtype=np.intp)
            self.dt[d[chon]] = t[chon]

            self.theo_d = CapAUC(y, d, kd, (m2, m4), chon)

    def tinh(self, trong_so_nguoi):
        z2 = self.theo_t.tinh(trong_so_nguoi)

        if self.theo_d is None:
            return z2, z2

        cung_doan = self.theo_d.tinh(trong_so_nguoi)

        z3 = tuple(
            a - dem(self.dt, b, self.k)
            for a, b in zip(z2, cung_doan)
        )

        return z2, z3


def bo_lan_luot(z, ma, ten, deu):
    d, b, c = z
    hop_le = d > 0

    if deu:
        mau = hop_le.astype(np.float64)
        tu = np.zeros_like(d, dtype=np.float64)
        np.divide(c - b, d, out=tu, where=hop_le)
    else:
        mau = d
        tu = c - b

    k = len(ten)
    mau_bo = dem(ma, mau, k)
    tu_bo = dem(ma, tu, k)

    mau_con = mau.sum() - mau_bo
    tu_con = tu.sum() - tu_bo

    gia_tri = chia(tu_con, mau_con)
    ok = (mau_bo > 0) & np.isfinite(gia_tri)

    if not np.any(ok):
        return {
            "so_lan_hop_le": 0,
            "nho_nhat": None,
            "lon_nhat": None,
        }

    def cuc_tri(v):
        bang = ok & np.isclose(
            gia_tri, v, atol=1e-14, rtol=0.0
        )
        return {
            "hieu": float(v),
            "ten": [str(a) for a in ten[bang]],
        }

    return {
        "so_lan_hop_le": int(ok.sum()),
        "nho_nhat": cuc_tri(np.min(gia_tri[ok])),
        "lon_nhat": cuc_tri(np.max(gia_tri[ok])),
    }


# ============================================================
# P1 đến P5 và bootstrap bắt cặp
# ============================================================

class PhanTich:
    def __init__(self, data):
        self.data = data
        self.y = data["y"]
        self.t = data["t"]
        self.u = data["u"]
        self.ht = data["ht"]

        self.n = len(self.y)
        self.kt = len(data["ten_t"])
        self.kh = len(data["ten_h"])
        self.ku = data["so_u"]

        self.m2, self.m4, self.g2, self.g4 = data["m"]
        self.a = self.m4 - self.m2

        self.toan_bo = CapAUC(
            self.y,
            np.zeros(self.n, dtype=np.intp),
            1,
            data["m"],
        )

        self.noi_bo = NoiBo(
            self.y,
            self.t,
            data["doan"],
            self.kt,
            data["so_doan"],
            self.m2,
            self.m4,
        )

        self.ok = self.noi_bo.ok

        # P5: nhóm 0 đủ điều kiện, nhóm 1 là phần còn lại.
        self.g5 = (~self.ok[self.t]).astype(np.intp)

        self.p5 = CapAUC(
            self.y,
            self.g5,
            2,
            (self.m2, self.m4),
        )

    def mot_lan(self, lan_rut):
        fh, fu = lan_rut

        # Số lần rút họ của mỗi công cụ.
        ft = fh[self.ht]

        # Trọng số người và trọng số đầy đủ của mỗi lượt.
        wu = fu[self.u]
        w = wu * ft[self.t]

        # P1
        tong = self.toan_bo.tinh(w)
        so_cap = tong[0][0]

        if so_cap > 0:
            auc4 = np.array([v[0] / so_cap for v in tong[1:]])
            n2, n4, g2, g4 = auc4
            hieu_n = n4 - n2
            hieu_g = g4 - g2
            D = hieu_n - hieu_g
        else:
            n2 = n4 = g2 = g4 = NAN
            hieu_n = hieu_g = D = NAN

        # P2, P3
        z2, z3 = self.noi_bo.tinh(wu)

        p2a = gop_cong_cu(z2, ft, deu=False)
        p2b = gop_cong_cu(z2, ft, deu=True)
        p3 = gop_cong_cu(z3, ft, deu=False)

        # P4
        giua = trong = ti_le = NAN

        if so_cap > 0:
            tong_w = dem(self.t, w, self.kt)
            tong_a = dem(self.t, w * self.a, self.kt)

            a_tb = np.zeros(self.kt, dtype=np.float64)
            np.divide(
                tong_a,
                tong_w,
                out=a_tb,
                where=tong_w > 0,
            )

            # Chỉ những dòng có trọng số dương mới cần được sắp.
            ix = np.flatnonzero(w > 0)
            x_giua = self.m2[ix] + a_tb[self.t[ix]]

            auc_giua = auc_diem_thay_doi(
                self.y[ix], x_giua, w[ix]
            )

            giua = auc_giua - n2
            trong = n4 - auc_giua

            if abs(hieu_n) >= EPS_TI_LE:
                ti_le = giua / hieu_n

        # P5
        d5, b5, c5 = self.p5.tinh(w)
        p5 = chia(c5 - b5, d5)

        return {
            "P1": np.array([n2, n4, g2, g4, D]),
            "P2a": p2a,
            "P2b": p2b,
            "P3": p3,
            "P4": np.array([giua, trong, ti_le, hieu_n]),
            "P5": p5,
        }

    def diem_goc(self):
        return self.mot_lan((
            np.ones(self.kh, dtype=np.float64),
            np.ones(self.ku, dtype=np.float64),
        ))

    def bootstrap(self):
        rng = np.random.default_rng(SEED)

        def rut():
            # Sinh tuần tự để kết quả không phụ thuộc lịch chạy luồng.
            fh = np.bincount(
                rng.integers(0, self.kh, size=self.kh),
                minlength=self.kh,
            ).astype(np.float64)

            fu = np.bincount(
                rng.integers(0, self.ku, size=self.ku),
                minlength=self.ku,
            ).astype(np.float64)

            return fh, fu

        ket_qua = []

        # Dữ liệu nhỏ chạy tuần tự để giảm chi phí điều phối.
        so_luong = SO_NHAN if self.n >= 10000 else 1

        if so_luong == 1:
            for _ in range(B):
                ket_qua.append(self.mot_lan(rut()))
        else:
            with ThreadPoolExecutor(max_workers=so_luong) as pool:
                for dau in range(0, B, 16):
                    lo = [rut() for _ in range(min(16, B - dau))]
                    ket_qua.extend(pool.map(self.mot_lan, lo))

        return {
            ten: np.stack([r[ten] for r in ket_qua], axis=0)
            for ten in ket_qua[0]
        }


def khoang(x):
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]

    if len(x) == 0:
        ci = [None, None]
    else:
        ci = np.percentile(x, [2.5, 97.5]).tolist()

    return {
        "CI95": ci,
        "B_hop_le": int(len(x)),
    }


def bao_cao_hieu(diem, boot):
    return {
        "AUC_N2": diem[0],
        "AUC_N4": diem[1],
        "hieu": diem[2],
        **khoang(boot[:, 2]),
    }


def bao_cao_p1_p5(pt, diem, boot):
    data = pt.data

    p1 = {
        "AUC_N2": diem["P1"][0],
        "AUC_N4": diem["P1"][1],
        "AUC_G2": diem["P1"][2],
        "AUC_G4": diem["P1"][3],
        "D": diem["P1"][4],
        **khoang(boot["P1"][:, 4]),
    }

    z2, z3 = pt.noi_bo.tinh(np.ones(pt.n))
    d2, b2, c2 = z2

    p2c = {}

    for ten, deu in (("a", False), ("b", True)):
        p2c[ten] = {
            "bo_cong_cu": bo_lan_luot(
                z2,
                np.arange(pt.kt, dtype=np.intp),
                data["ten_t"],
                deu,
            ),
            "bo_ho": bo_lan_luot(
                z2,
                pt.ht,
                data["ten_h"],
                deu,
            ),
        }

    chenh = (c2 - b2)[pt.ok]

    p2 = {
        "nguong_moi_lop": NGUONG_LOP,
        "so_cong_cu": int(pt.ok.sum()),
        "so_ho": int(np.unique(pt.ht[pt.ok]).size),
        "so_cap": int(d2.sum()),
        "a": bao_cao_hieu(diem["P2a"], boot["P2a"]),
        "b": bao_cao_hieu(diem["P2b"], boot["P2b"]),
        "c": p2c,
        "d": {
            "am": int(np.sum(chenh < 0)),
            "duong": int(np.sum(chenh > 0)),
            "bang_0": int(np.sum(chenh == 0)),
        },
    }

    p3 = {
        "so_cap_ban_dau": int(d2.sum()),
        "so_cap_bi_bo": int(d2.sum() - z3[0].sum()),
        "so_cap_con_lai": int(z3[0].sum()),
        "so_cong_cu_con_cap": int(np.sum(z3[0] > 0)),
        **bao_cao_hieu(diem["P3"], boot["P3"]),
    }

    mau = boot["P4"][:, 3]
    on_dinh = np.isfinite(mau)
    gan_0 = on_dinh & (np.abs(mau) < EPS_TI_LE)

    p4 = {}

    for j, ten in enumerate(("giua", "trong", "ti_le")):
        p4[ten] = {
            "gia_tri": diem["P4"][j],
            **khoang(boot["P4"][:, j]),
        }

    p4.update({
        "tong_hieu": diem["P4"][3],
        "nguong_mau_so": EPS_TI_LE,
        "mau_so_goc_gan_0": (
            bool(abs(diem["P4"][3]) < EPS_TI_LE)
            if np.isfinite(diem["P4"][3]) else None
        ),
        "so_lan_mau_so_gan_0": int(gan_0.sum()),
        "so_lan_mau_so_khong_xac_dinh": int((~on_dinh).sum()),
    })

    p5 = {}

    for j, ten in enumerate(("du_dieu_kien", "con_lai")):
        ix = pt.g5 == j
        so_luot = int(ix.sum())

        p5[ten] = {
            "so_luot": so_luot,
            "so_cong_cu": int(
                pt.ok.sum() if j == 0 else (~pt.ok).sum()
            ),
            "ti_le_nen": float(pt.y[ix].mean()) if so_luot else NAN,
            "hieu": diem["P5"][j],
            **khoang(boot["P5"][:, j]),
        }

    return {
        "P1": p1,
        "P2": p2,
        "P3": p3,
        "P4": p4,
        "P5": p5,
    }


# ============================================================
# P6
# ============================================================

def thong_ke_tan_so(a):
    s = pd.Series(np.asarray(a).reshape(-1))

    if s.dtype.kind in "OUS":
        s = s.astype("string").str.strip()
        s = s.mask(s.eq(""))

        # Chuẩn hóa các tần số dạng chuỗi số.
        try:
            s = pd.to_numeric(s, errors="raise")
        except (TypeError, ValueError):
            pass

    so_thieu = int(s.isna().sum())
    vc = s.dropna().value_counts(sort=False)

    def nhan(v):
        if isinstance(v, (float, np.floating)):
            if np.isfinite(v) and float(v).is_integer():
                return str(int(v))
        return str(v)

    tan_suat = {
        nhan(k): int(v)
        for k, v in vc.items()
    }

    return {
        "so_phan_tu": int(len(s)),
        "so_khac_nhau": int(len(vc)),
        "so_thieu": so_thieu,
        "tan_suat": tan_suat,
    }


def p6(tep):
    out = {}

    if "diem_doan.csv" in tep:
        df = pd.read_csv(
            tep["diem_doan.csv"],
            encoding="utf-8-sig",
            usecols=["k", "trang_thai", "sr"],
        )
        out["diem_doan.csv"] = thong_ke_tan_so(df["sr"])
    else:
        out["diem_doan.csv"] = None

    if "tieng.npz" in tep:
        with np.load(tep["tieng.npz"], allow_pickle=True) as z:
            out["tieng.npz"] = thong_ke_tan_so(doc_mang(z, "s"))
    else:
        out["tieng.npz"] = None

    return out


# ============================================================
# P7
# ============================================================

def sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    p = np.empty_like(x)

    duong = x >= 0
    p[duong] = 1.0 / (1.0 + np.exp(-x[duong]))

    e = np.exp(x[~duong])
    p[~duong] = e / (1.0 + e)

    return p


def chi_so_xac_suat(y, x):
    p = sigmoid(x)

    brier = np.mean((p - y) ** 2)

    # Log loss từ logit, ổn định cả với logit rất lớn.
    log_loss = np.mean(np.logaddexp(0.0, np.where(y == 1, -x, x)))

    if np.any(y == 1):
        precision, recall, _ = precision_recall_curve(y, p)
        pr_auc = auc(recall, precision)
        ap = average_precision_score(y, p)
    else:
        pr_auc = NAN
        ap = NAN

    return {
        "Brier": float(brier),
        "log_loss": float(log_loss),
        "PR_AUC": float(pr_auc),
        "AP": float(ap),
        "ti_le_nen": float(np.mean(y)),
    }


def p7(data):
    y = data["y"]
    nhom = data["nhom"]
    n2, n4 = data["m"][:2]
    prob = sigmoid(n4)

    phan = np.empty(len(y), dtype=np.int8)

    for g in range(10):
        ix = np.flatnonzero(nhom == g)

        if len(ix) == 0:
            continue

        o = ix[np.argsort(prob[ix], kind="stable")]

        # Chia theo thứ hạng trong riêng từng nhóm thử.
        phan[o] = (10 * np.arange(len(o)) // len(o)).astype(np.int8)

    so = np.bincount(phan, minlength=10)
    tong_p = np.bincount(phan, weights=prob, minlength=10)
    tong_y = np.bincount(phan, weights=y, minlength=10)

    tb_p = chia(tong_p, so)
    tb_y = chia(tong_y, so)

    bang = [
        {
            "phan": j + 1,
            "so_luot": int(so[j]),
            "xac_suat_tb": tb_p[j],
            "ti_le_lua_that": tb_y[j],
        }
        for j in range(10)
    ]

    return {
        "N2": chi_so_xac_suat(y, n2),
        "N4": chi_so_xac_suat(y, n4),
        "muoi_phan_N4": bang,
    }


# ============================================================
# Tự kiểm độc lập
# ============================================================

def gan_bang(a, b):
    np.testing.assert_allclose(
        a, b, rtol=1e-11, atol=1e-12, equal_nan=True
    )


def tu_kiem_auc():
    rng = np.random.default_rng(1789)

    for n in (31, 127, 503):
        for _ in range(8):
            y = rng.integers(0, 2, size=n, dtype=np.int8)
            y[:2] = [0, 1]

            x = np.round(rng.normal(size=n), 1)
            w = rng.integers(0, 5, size=n).astype(np.float64)
            w[:2] = 1.0

            g = np.zeros(n, dtype=np.intp)
            nhanh = CapAUC(y, g, 1, (x,))
            d, a = nhanh.tinh(w)

            dung = roc_auc_score(y, x, sample_weight=w)

            gan_bang(a[0] / d[0], dung)
            gan_bang(auc_diem_thay_doi(y, x, w), dung)

            # Kiểm thêm trường hợp mọi điểm bằng nhau.
            x0 = np.ones(n)
            d0, a0 = CapAUC(y, g, 1, (x0,)).tinh(w)
            gan_bang(a0[0] / d0[0], 0.5)

            # Kiểm AUC có phân nhóm với trọng số không nguyên.
            gg = rng.integers(0, 5, size=n, dtype=np.intp)
            ww = rng.random(n) * 3.0
            dd, aa = CapAUC(y, gg, 5, (x,)).tinh(ww)

            for j in range(5):
                ix = gg == j
                if dd[j] > 0:
                    dung_j = roc_auc_score(
                        y[ix], x[ix], sample_weight=ww[ix]
                    )
                    gan_bang(aa[j] / dd[j], dung_j)


def tu_kiem_p2_p3():
    rng = np.random.default_rng(2468)

    k = 6
    moi_t = 44
    t = np.repeat(np.arange(k), moi_t)
    j = np.tile(np.arange(moi_t), k)
    y = (j % 2).astype(np.int8)

    # Công cụ cuối chỉ có 19 lượt dương.
    y[t == 5] = (j[t == 5] < 19).astype(np.int8)

    doan = t * 5 + j % 5
    so_doan = k * 5

    m2 = rng.integers(-3, 4, size=len(y)).astype(float)
    m4 = rng.integers(-3, 4, size=len(y)).astype(float)

    ht = np.array([0, 0, 1, 2, 3, 1])
    uid = (j + 2 * t) % 7

    # Cho phép một lần rút làm mất lớp dương ở công cụ 3.
    uid[(t == 3) & (y == 1)] = 7

    nhanh = NoiBo(y, t, doan, k, so_doan, m2, m4)

    np.testing.assert_array_equal(
        nhanh.ok,
        np.array([True, True, True, True, True, False]),
    )

    cac_lan = [
        (
            np.ones(4, dtype=float),
            np.ones(8, dtype=float),
        ),
        (
            np.array([3, 1, 2, 0], dtype=float),
            np.array([1, 0, 3, 2, 1, 4, 0, 0], dtype=float),
        ),
        (
            np.array([0, 2, 1, 3], dtype=float),
            np.array([2, 1, 1, 0, 3, 1, 2, 1], dtype=float),
        ),
    ]

    for fh, fu in cac_lan:
        w = fu[uid]
        ft = fh[ht]

        z2, z3 = nhanh.tinh(w)

        truc_tiep_a = []
        truc_tiep_b = []

        d3 = np.zeros(k)
        b3 = np.zeros(k)
        c3 = np.zeros(k)

        for a in range(k):
            ix = t == a
            ip = np.flatnonzero(ix & (y == 1))
            inn = np.flatnonzero(ix & (y == 0))

            if len(ip) < NGUONG_LOP or len(inn) < NGUONG_LOP:
                continue

            so_cap = w[ip].sum() * w[inn].sum()

            if so_cap > 0:
                auc2 = roc_auc_score(
                    y[ix], m2[ix], sample_weight=w[ix]
                )
                auc4 = roc_auc_score(
                    y[ix], m4[ix], sample_weight=w[ix]
                )

                gan_bang(z2[0][a], so_cap)
                gan_bang(z2[1][a], auc2 * so_cap)
                gan_bang(z2[2][a], auc4 * so_cap)

                if ft[a] > 0:
                    truc_tiep_a.append(
                        (ft[a] * so_cap, auc2, auc4)
                    )
                    truc_tiep_b.append(
                        (ft[a], auc2, auc4)
                    )
            else:
                gan_bang(z2[0][a], 0.0)

            # P3 bằng vòng lặp từng cặp, độc lập với mã tính nhanh.
            for i in ip:
                for l in inn:
                    if doan[i] == doan[l]:
                        continue

                    q = w[i] * w[l]

                    d3[a] += q
                    b3[a] += q * (
                        float(m2[i] > m2[l])
                        + 0.5 * float(m2[i] == m2[l])
                    )
                    c3[a] += q * (
                        float(m4[i] > m4[l])
                        + 0.5 * float(m4[i] == m4[l])
                    )

        def tb_truc_tiep(ds):
            if not ds:
                return np.full(3, np.nan)

            v = np.asarray(ds)
            a2 = np.average(v[:, 1], weights=v[:, 0])
            a4 = np.average(v[:, 2], weights=v[:, 0])

            return np.array([a2, a4, a4 - a2])

        gan_bang(
            gop_cong_cu(z2, ft, deu=False),
            tb_truc_tiep(truc_tiep_a),
        )
        gan_bang(
            gop_cong_cu(z2, ft, deu=True),
            tb_truc_tiep(truc_tiep_b),
        )

        gan_bang(z3[0], d3)
        gan_bang(z3[1], b3)
        gan_bang(z3[2], c3)

        mau = np.sum(ft * d3)

        if mau > 0:
            dung3 = np.array([
                np.sum(ft * b3) / mau,
                np.sum(ft * c3) / mau,
                np.sum(ft * (c3 - b3)) / mau,
            ])
        else:
            dung3 = np.full(3, np.nan)

        gan_bang(gop_cong_cu(z3, ft), dung3)


def tu_kiem():
    tu_kiem_auc()
    tu_kiem_p2_p3()


# ============================================================
# Dữ liệu giả cho --thu
# ============================================================

def tao_du_lieu_gia(root):
    rng = np.random.default_rng(2026)

    root = Path(root)
    a = root / "du_doan" / "ho"
    b = root / "du_doan" / "boosting"
    c = root / "thong_tin"

    for p in (a, b, c):
        p.mkdir(parents=True, exist_ok=True)

    kt = 12
    moi_t = 80
    n = kt * moi_t

    t = np.repeat(np.arange(kt), moi_t)
    j = np.tile(np.arange(moi_t), kt)

    uid = rng.integers(0, 45, size=n)
    ten_t = np.array([f"CC{i:02d}" for i in range(kt)])
    attack_id = ten_t[t]

    # Cùng filename có thể xuất hiện ở nhiều công cụ.
    filename = np.array([f"doan_{v % 12:02d}.wav" for v in j])

    y = np.zeros(n, dtype=np.int8)
    so_duong = [25, 30, 35, 40, 45, 50, 55, 60, 19, 12, 70, 0]

    for i, so in enumerate(so_duong):
        ix = np.flatnonzero(t == i)
        y[rng.choice(ix, size=so, replace=False)] = 1

    nhom = ((t * 3 + j) % 10).astype(np.int8)
    luot = np.arange(n, dtype=np.int64)

    hieu_ung = rng.normal(0, 0.35, size=kt)[t]
    nguoi = rng.normal(0, 0.25, size=45)[uid]

    m2 = np.round(
        0.55 * (2 * y - 1) + hieu_ung + nguoi
        + rng.normal(size=n),
        1,
    )

    m4 = np.round(
        m2 + 0.20 * (2 * y - 1)
        + rng.normal(0, 0.35, size=kt)[t]
        + rng.normal(0, 0.30, size=n),
        1,
    )

    g2 = np.round(
        0.60 * (2 * y - 1) + rng.normal(size=n),
        1,
    )

    g4 = np.round(
        g2 + 0.10 * (2 * y - 1)
        + rng.normal(0, 0.35, size=n),
        1,
    )

    chung = {
        "y": y,
        "uid": uid,
        "attack_id": attack_id,
        "filename": filename,
        "luot": luot,
        "nhom": nhom,
    }

    np.savez_compressed(
        a / "dd_ho.npz",
        **chung,
        m_N2=m2,
        m_N4=m4,
    )

    np.savez_compressed(
        b / "dd_boosting.npz",
        **chung,
        m_G2=g2,
        m_G4=g4,
    )

    pd.DataFrame({
        "attack_id": ten_t,
        "ho": [f"HO{i // 2:02d}" for i in range(kt)],
    }).to_csv(c / "vo_ho.csv", index=False)

    sr = rng.choice(
        np.array([16000.0, 22050.0, 44100.0, 48000.0]),
        size=kt * 12,
    )

    sr[[2, 17, 31]] = np.nan

    pd.DataFrame({
        "k": np.arange(len(sr)),
        "trang_thai": np.where(np.isnan(sr), "thieu", "ok"),
        "sr": pd.array(sr, dtype="Int64"),
    }).to_csv(c / "diem_doan.csv", index=False)

    np.savez_compressed(c / "tieng.npz", s=sr)


# ============================================================
# JSON và dòng TOM
# ============================================================

def chuan_json(x, lam_tron=False):
    if isinstance(x, dict):
        return {
            str(k): chuan_json(v, lam_tron)
            for k, v in x.items()
        }

    if isinstance(x, (list, tuple, np.ndarray)):
        return [chuan_json(v, lam_tron) for v in x]

    if isinstance(x, (bool, np.bool_)):
        return bool(x)

    if isinstance(x, (int, np.integer)):
        return int(x)

    if isinstance(x, (float, np.floating)):
        x = float(x)

        if not np.isfinite(x):
            return None

        if lam_tron:
            x = round(x, 5)
            if x == 0:
                return 0.0

        return x

    return x


def rut_gon(x):
    if isinstance(x, dict):
        out = {}

        for k, v in x.items():
            if k == "muoi_phan_N4":
                continue

            if k == "tan_suat" and isinstance(v, dict) and len(v) > 8:
                continue

            if k == "ten" and isinstance(v, list) and len(v) > 3:
                out["ten"] = v[:3]
                out["so_ten"] = len(v)
                continue

            out[k] = rut_gon(v)

        return out

    if isinstance(x, list):
        return [rut_gon(v) for v in x]

    return x


def duong_dan_ra(ra):
    p = Path(ra).expanduser()

    if p.is_dir() or (not p.exists() and p.suffix.lower() != ".json"):
        p = p / "ket_qua.json"

    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def chay(vao, ra, thu):
    bat_dau = time.perf_counter()

    tep = tim_tep(vao)
    data = doc_du_lieu(tep)

    pt = PhanTich(data)
    diem = pt.diem_goc()
    boot = pt.bootstrap()

    ket_qua = bao_cao_p1_p5(pt, diem, boot)
    ket_qua["P6"] = p6(tep)
    ket_qua["P7"] = p7(data)

    meta = {
        "du_lieu_gia": thu,
        "so_luot": pt.n,
        "so_nguoi": pt.ku,
        "so_cong_cu": pt.kt,
        "so_ho": pt.kh,
        "so_doan": data["so_doan"],
        "so_luot_theo_nhom": np.bincount(
            data["nhom"], minlength=10
        ).tolist(),
        "bootstrap": {
            "B": B,
            "seed": SEED,
            "percentile": [2.5, 97.5],
            "rut_lai": ["ho", "nguoi"],
            "nguong_ti_le_P4": EPS_TI_LE,
        },
        "tu_kiem": "dat",
        "thoi_gian_giay": time.perf_counter() - bat_dau,
    }

    day_du = chuan_json({
        "thong_tin": meta,
        **ket_qua,
    })

    p = duong_dan_ra(ra)

    for nguon in tep.values():
        if p.resolve() == nguon.resolve():
            raise ValueError(f"Đường dẫn đầu ra trùng tệp đầu vào: {p}")

    with p.open("w", encoding="utf-8") as f:
        json.dump(
            day_du,
            f,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        f.write("\n")

    tom = chuan_json(rut_gon(ket_qua), lam_tron=True)

    print(
        "TOM " + json.dumps(
            tom,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Phân tích P1–P7 từ dự đoán đã lưu."
    )

    parser.add_argument(
        "--vao",
        default=".",
        help="Thư mục gốc chứa dữ liệu đầu vào",
    )

    parser.add_argument(
        "--ra",
        default="ket_qua.json",
        help="Đường dẫn tệp JSON hoặc thư mục đầu ra",
    )

    parser.add_argument(
        "--thu",
        action="store_true",
        help="Tạo dữ liệu giả nhỏ và chạy đủ 2.000 lần bootstrap",
    )

    args = parser.parse_args()

    tu_kiem()

    if args.thu:
        with tempfile.TemporaryDirectory(prefix="kiem_tra_p1_p7_") as tmp:
            tao_du_lieu_gia(tmp)
            chay(tmp, args.ra, True)
    else:
        chay(args.vao, args.ra, False)


if __name__ == "__main__":
    main()
