#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Lưu thành kiem_tra_v2.py

Chạy thử:
    python kiem_tra_v2.py --thu --ra ket_qua_thu

Chạy dữ liệu thật:
    python kiem_tra_v2.py --vao du_lieu --ra ket_qua

Nếu NPZ chứa mảng object và nguồn dữ liệu đáng tin cậy:
    python kiem_tra_v2.py --vao du_lieu --ra ket_qua --tin-npz

Tệp kết quả:
    ket_qua.json
    du_doan_doc_lap.npz

Dòng TOM trên stdout chứa JSON gọn, làm tròn 5 chữ số.
"""

import os

for var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[var] = "4"

import argparse
import json
import tempfile
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


CS = np.array([0.0003, 0.001, 0.003, 0.01, 0.03, 0.1])
N_BOOT = 2000
SEED_BOOT = 0
SEED_PCA = 0

N_OUTER = 10
N_INNER = 4
SEED_OUTER = 0
SEED_INNER = 1

MODELS = ("N2", "N4", "N5", "N6")
N_MODELS = len(MODELS)

# Mỗi bộ gồm tên phép so sánh, chỉ số mô hình đầy đủ,
# chỉ số mô hình mốc.
COMPARISONS = (
    ("N6-N5", 3, 2),
    ("N4-N2", 1, 0),
    ("N5-N2", 2, 0),
)

WITHIN_COMPARISONS = COMPARISONS[:2]

MIN_POS_TOOL = 20
MIN_NEG_TOOL = 20

DEV = {
    "dev01-xttsv2-full":
        "tts_models_multilingual_multi-dataset_xtts_v2",
    "dev01-ljjets-full":
        "tts_models_en_ljspeech_vits",
}


def tim_tep(root, name):
    paths = sorted(p for p in root.rglob(name) if p.is_file())

    if len(paths) != 1:
        raise ValueError(
            f"Cần đúng một tệp {name}, tìm được {len(paths)}: {paths}"
        )

    return paths[0]


def thanh_chu(x):
    if isinstance(x, (bytes, np.bytes_)):
        return x.decode("utf-8")
    return str(x)


def chuan_ten(x):
    return "".join(c for c in thanh_chu(x).lower() if c.isalnum())


def kiem_tra_ten(names, source):
    seen = {}

    for name in set(names):
        key = chuan_ten(name)

        if not key:
            raise ValueError(
                f"Tên rỗng sau chuẩn hóa trong {source}: {name!r}"
            )

        if key in seen and seen[key] != name:
            raise ValueError(
                f"Đụng tên trong {source}: {seen[key]!r} và {name!r}"
            )

        seen[key] = name


def tach_khoa(raw):
    parts = thanh_chu(raw).replace("\\", "/").split("/")

    if len(parts) < 2 or parts[:2] != ["fake", "en"]:
        return None

    if len(parts) != 4 or not parts[2] or not parts[3]:
        raise ValueError(f"Khóa sai định dạng: {raw!r}")

    folder, filename = parts[2:]
    normalized = chuan_ten(folder)

    if not normalized:
        raise ValueError(f"Tên công cụ không hợp lệ: {raw!r}")

    return folder, (normalized, filename)


def doc_npz(path, fields, trusted):
    try:
        with np.load(path, allow_pickle=trusted) as z:
            result = {field: z[field] for field in fields}
    except ValueError as exc:
        if "Object arrays" in str(exc):
            raise ValueError(
                f"{path} chứa mảng object. Nếu tin cậy nguồn dữ liệu, "
                "hãy dùng --tin-npz."
            ) from exc
        raise

    keys = result["k"].reshape(-1)

    for field in fields:
        if field != "k" and len(result[field]) != len(keys):
            raise ValueError(f"Sai số dòng {field} trong {path}")

    index = {}
    folders = set()

    for i, raw in enumerate(keys):
        parsed = tach_khoa(raw)

        if parsed is None:
            continue

        folder, key = parsed
        folders.add(folder)

        if key in index:
            raise ValueError(f"Khóa đoạn bị trùng trong {path}: {key!r}")

        index[key] = i

    kiem_tra_ten(folders, path.name)

    if result["e"].ndim != 2:
        raise ValueError(f"e phải là ma trận hai chiều trong {path}")

    result["index"] = index
    return result


def doc_du_lieu(root, trusted):
    d = pd.read_csv(
        tim_tep(root, "data.csv"),
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )

    h = pd.read_csv(
        tim_tep(root, "vo_ho.csv"),
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )

    required = {
        "uid", "rounds_played", "attack_id", "filename",
        "true_label", "user_decision", "ml_decision",
    }

    if not required.issubset(d.columns):
        raise ValueError(f"Thiếu cột: {required - set(d.columns)}")

    if not {"attack_id", "ho", "ly_do"}.issubset(h.columns):
        raise ValueError("vo_ho.csv thiếu cột")

    if (d["uid"] == "").any():
        raise ValueError("Có uid rỗng")

    for col in ["true_label", "user_decision"]:
        if not d[col].isin(["fake", "real"]).all():
            raise ValueError(f"Có nhãn không hợp lệ trong {col}")

    if (h["ho"] == "").any() or (h["attack_id"] == "").any():
        raise ValueError("Bảng họ có tên hoặc họ rỗng")

    if h.groupby("attack_id")["ho"].nunique().gt(1).any():
        raise ValueError("Một attack_id thuộc nhiều họ")

    fam_map = dict(zip(h["attack_id"], h["ho"]))

    fake_ids = set(d.loc[d["true_label"].eq("fake"), "attack_id"])
    kiem_tra_ten(fake_ids | set(fam_map), "attack_id")

    history_map = fam_map.copy()

    for alias, target in DEV.items():
        if alias in fake_ids:
            if target not in fam_map:
                raise ValueError(f"Thiếu công cụ tham chiếu {target}")
            history_map[alias] = fam_map[target]

    d["_original"] = np.arange(len(d))

    d["rounds_played"] = pd.to_numeric(
        d["rounds_played"], errors="raise"
    )

    if not np.isfinite(d["rounds_played"].to_numpy()).all():
        raise ValueError("rounds_played không hữu hạn")

    d = d.sort_values(
        ["uid", "rounds_played", "_original"],
        kind="stable",
    ).reset_index(drop=True)

    # Các biến lịch sử được định nghĩa trên toàn bộ data.csv.
    d["_ho_ls"] = d["attack_id"].map(history_map).fillna("")
    d["_n"] = d.groupby("uid", sort=False).cumcount()

    audio = doc_npz(
        tim_tep(root, "tieng.npz"),
        ["k", "L", "s", "e"],
        trusted,
    )

    words = doc_npz(
        tim_tep(root, "loi.npz"),
        ["k", "e", "chu"],
        trusted,
    )

    audio["L"] = np.asarray(audio["L"], dtype=np.float64).reshape(-1)

    if len(audio["L"]) != len(audio["k"].reshape(-1)):
        raise ValueError("L phải có một giá trị mỗi đoạn")

    if words["chu"].ndim != 2 or words["chu"].shape[1] < 2:
        raise ValueError("chu phải có ít nhất hai cột")

    if words["e"].shape[1] != 384:
        raise ValueError("MiniLM phải có 384 chiều")

    first = ~d.duplicated(
        ["uid", "attack_id", "filename"], keep="first"
    )

    attack_lower = d["attack_id"].str.lower()

    excluded = (
        attack_lower.eq("inthewild")
        | attack_lower.str.startswith(("asvspoof5", "dev01"))
    )

    use = (
        d["true_label"].eq("fake")
        & d["attack_id"].isin(fam_map)
        & ~excluded
        & first
    )

    m = d.loc[use].copy()
    m["_row"] = m.index.to_numpy()

    keys = [
        (chuan_ten(a), f)
        for a, f in zip(m["attack_id"], m["filename"])
    ]

    m["_audio"] = [audio["index"].get(k, -1) for k in keys]
    m["_word"] = [words["index"].get(k, -1) for k in keys]

    m = m.loc[m["_audio"] >= 0].copy()

    if (m["_word"] < 0).any():
        missing = m.loc[
            m["_word"] < 0, ["attack_id", "filename"]
        ]
        raise ValueError(
            f"Thiếu đặc trưng lời cho {len(missing)} dòng:\n"
            f"{missing.head(10)}"
        )

    m["ho"] = m["attack_id"].map(fam_map)
    m = m.reset_index(drop=True)

    if len(m) == 0:
        raise ValueError("Không còn dòng dùng được ở phép cũ")

    assert not m.duplicated(
        ["uid", "attack_id", "filename"]
    ).any()

    assert m["ho"].notna().all()
    assert np.all(m["_audio"].to_numpy() >= 0)
    assert np.all(m["_word"].to_numpy() >= 0)

    # m ở đây vẫn là toàn bộ tập lượt của phép cũ.
    return d, m, audio, words


def doc_mot_diem(raw, column, key):
    value = thanh_chu(raw).strip()

    if value == "" or value.lower() == "nan":
        return np.nan

    try:
        number = float(value)
    except ValueError as exc:
        raise ValueError(
            f"Giá trị {column} không hợp lệ tại {key!r}: {raw!r}"
        ) from exc

    if not np.isfinite(number):
        raise ValueError(
            f"Giá trị {column} không hữu hạn tại {key!r}: {raw!r}"
        )

    return number


def doc_diem(root, audio):
    path = tim_tep(root, "diem_doan.csv")

    table = pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )

    required = {
        "k", "trang_thai", "L", "sr", "mos", "do",
        *(f"tc{i}" for i in range(12)),
    }

    if not required.issubset(table.columns):
        raise ValueError(
            f"diem_doan.csv thiếu cột: {required - set(table.columns)}"
        )

    n_audio = len(audio["k"].reshape(-1))

    # Chỉ số hàng của scores trùng với chỉ số hàng trong tieng.npz.
    scores = np.full((n_audio, 2), np.nan, dtype=np.float64)
    present = np.zeros(n_audio, dtype=bool)

    seen_raw = set()
    seen_keys = set()
    matched_folders = set()
    ignored = 0

    for raw_key, raw_mos, raw_do in table[
        ["k", "mos", "do"]
    ].itertuples(index=False, name=None):

        raw_key = thanh_chu(raw_key).replace("\\", "/")

        if not raw_key:
            raise ValueError("Có khóa rỗng trong diem_doan.csv")

        if raw_key in seen_raw:
            raise ValueError(f"Khóa trùng trong {path}: {raw_key!r}")

        seen_raw.add(raw_key)

        parsed = tach_khoa(raw_key)

        if parsed is None:
            ignored += 1
            continue

        folder, key = parsed

        # Phát hiện cả khóa trùng sau chuẩn hóa tên công cụ,
        # kể cả khi đoạn không xuất hiện trong tieng.npz.
        if key in seen_keys:
            raise ValueError(
                f"Khóa trùng sau chuẩn hóa trong {path}: {key!r}"
            )

        seen_keys.add(key)

        idx = audio["index"].get(key)

        if idx is None:
            ignored += 1
            continue

        matched_folders.add(folder)

        assert not present[idx]
        present[idx] = True

        scores[idx, 0] = doc_mot_diem(raw_mos, "mos", raw_key)
        scores[idx, 1] = doc_mot_diem(raw_do, "do", raw_key)

    kiem_tra_ten(matched_folders, path.name)

    assert int(present.sum()) + ignored == len(table)

    info = {
        "so_dong_csv": int(len(table)),
        "so_khoa_khop_tieng_npz": int(present.sum()),
        "so_khoa_bo_qua": int(ignored),
    }

    return scores, present, info


def loc_du_diem(m_old, scores, present):
    old_ids = np.unique(
        m_old["_audio"].to_numpy(dtype=np.int64)
    )

    if len(old_ids) == 0:
        raise ValueError("Không có đoạn ở phép cũ")

    old_scores = scores[old_ids]

    has_mos = np.isfinite(old_scores[:, 0])
    has_do = np.isfinite(old_scores[:, 1])
    complete = has_mos & has_do

    n_old = len(old_ids)
    n_complete = int(complete.sum())
    coverage = n_complete / n_old

    info = {
        "so_doan_phep_cu": int(n_old),
        "so_doan_du_diem": n_complete,
        "so_doan_thieu_diem": int(n_old - n_complete),
        "so_doan_khong_co_khoa_csv": int(
            (~present[old_ids]).sum()
        ),
        "so_doan_thieu_mos": int((~has_mos).sum()),
        "so_doan_thieu_do": int((~has_do).sum()),
        "ti_le_du_diem": float(coverage),
        "phan_tram_du_diem": float(100.0 * coverage),
        "canh_bao": "CHUA DU 95%" if coverage < 0.95 else None,
        "so_dong_phep_cu": int(len(m_old)),
    }

    print(
        f"Tỉ lệ đoạn đủ điểm: {n_complete}/{n_old} "
        f"({100.0 * coverage:.5f}%)",
        flush=True,
    )

    if coverage < 0.95:
        print("CHUA DU 95%", flush=True)

    ids = m_old["_audio"].to_numpy(dtype=np.int64)
    keep = np.isfinite(scores[ids]).all(axis=1)

    m = m_old.loc[keep].copy().reset_index(drop=True)

    if len(m) == 0:
        raise ValueError("Không còn lượt có đủ cả mos và do")

    selected = scores[m["_audio"].to_numpy(dtype=np.int64)]

    m["mos"] = selected[:, 0]
    m["do"] = selected[:, 1]

    info["so_dong_du_diem"] = int(len(m))
    info["so_dong_bi_loai"] = int(len(m_old) - len(m))

    assert np.isfinite(m[["mos", "do"]].to_numpy()).all()
    assert m["_audio"].nunique() == n_complete
    assert set(m["_audio"]) == set(old_ids[complete])

    assert not m.duplicated(
        ["uid", "attack_id", "filename"]
    ).any()

    return m, info


class LichSu:
    def __init__(self, d, m):
        self.rows = m["_row"].to_numpy(dtype=np.int64)
        self.n_all = d["_n"].to_numpy(dtype=np.int64)
        self.n = self.n_all[self.rows]
        self.starts = self.rows - self.n

        self.fake = d["true_label"].eq("fake").to_numpy()
        self.real = d["user_decision"].eq("real").to_numpy()

        self.correct = (
            d["user_decision"] == d["true_label"]
        ).to_numpy()

        self.family = d["_ho_ls"].to_numpy()

        # Ba tử số, mẫu số mọi lượt, mẫu số lượt giả.
        self.events = np.column_stack([
            self.real,
            self.correct,
            self.real & self.fake,
            np.ones(len(d), dtype=bool),
            self.fake,
        ]).astype(np.int64)

        self.uid = d["uid"].to_numpy()

        assert np.all(self.starts >= 0)
        assert np.all(self.starts <= self.rows)
        assert np.all(self.uid[self.rows] == m["uid"].to_numpy())
        assert np.all(self.uid[self.starts] == self.uid[self.rows])

    def dem(self, held):
        forbidden = self.fake & np.isin(
            self.family, list(held)
        )

        keep = ~forbidden

        assert set(
            self.family[keep & self.fake]
        ).isdisjoint(held)

        events = self.events.copy()
        events[forbidden] = 0

        assert not np.any(events[forbidden])

        # prefix[i] chỉ chứa các lượt trước i.
        prefix = np.zeros(
            (len(events) + 1, events.shape[1]), dtype=np.int64
        )

        np.cumsum(events, axis=0, out=prefix[1:])

        counts = prefix[self.rows] - prefix[self.starts]

        assert np.all(counts >= 0)
        assert np.all(counts[:, 3] <= self.n)
        assert np.all(counts[:, 4] <= counts[:, 3])
        assert np.all(counts[:, 0] <= counts[:, 3])
        assert np.all(counts[:, 1] <= counts[:, 3])
        assert np.all(counts[:, 2] <= counts[:, 4])

        return counts

    def dac_trung(self, train, held, test_mode=False):
        counts = self.dem(held)

        if test_mode:
            # Đối chiếu với phép đếm trực tiếp trên toàn bộ lịch sử.
            sample = np.linspace(
                0, len(self.rows) - 1,
                min(30, len(self.rows)), dtype=int
            )

            for i in sample:
                r = self.rows[i]
                prev = np.arange(self.starts[i], r)

                assert np.all(self.uid[prev] == self.uid[r])
                assert len(prev) == self.n[i]

                allowed = [
                    j for j in prev
                    if not (
                        self.fake[j] and self.family[j] in held
                    )
                ]

                direct = self.events[
                    np.asarray(allowed, dtype=int)
                ].sum(axis=0)

                np.testing.assert_array_equal(counts[i], direct)

        num = counts[:, :3].astype(np.float64)
        den = counts[:, [3, 3, 4]].astype(np.float64)

        # Các xác suất làm trơn chỉ được ước lượng từ tập học.
        total_num = num[train].sum(axis=0)
        total_den = den[train].sum(axis=0)

        p = np.divide(
            total_num,
            total_den,
            out=np.full(3, 0.5),
            where=total_den > 0,
        )

        p = np.clip(p, 0.01, 0.99)

        rate = (num + 3.0 * p) / (den + 3.0)
        logit = np.log(rate) - np.log1p(-rate)

        result = np.column_stack([
            logit[:, 0],
            logit[:, 0] * np.minimum(self.n, 20) / 20.0,
            np.log1p(self.n),
            logit[:, 1],
            logit[:, 2],
        ])

        assert result.shape == (len(self.rows), 5)
        assert np.isfinite(result).all()

        return result


def bang_nhom_ngoai(m_old):
    # Phải gọi trước khi bỏ bất kỳ lượt thiếu điểm nào.
    families = np.unique(m_old["ho"].to_numpy())

    if len(families) < N_OUTER:
        raise ValueError(
            f"Chỉ có {len(families)} họ cho {N_OUTER} nhóm ngoài"
        )

    shuffled = np.random.default_rng(
        SEED_OUTER
    ).permutation(families)

    groups = tuple(
        frozenset(shuffled[fold::N_OUTER].tolist())
        for fold in range(N_OUTER)
    )

    assert len(groups) == N_OUTER
    assert all(len(group) > 0 for group in groups)
    assert set().union(*groups) == set(families)
    assert sum(len(group) for group in groups) == len(families)

    return groups


def chia_nhom(
    pool, family, filename, nfold, seed, fixed_groups=None
):
    families = np.unique(family[pool])
    available = set(families.tolist())

    if fixed_groups is None:
        if len(families) < nfold:
            raise ValueError(
                f"Chỉ có {len(families)} họ cho {nfold} nhóm"
            )

        shuffled = np.random.default_rng(seed).permutation(families)

        groups = [
            set(shuffled[fold::nfold].tolist())
            for fold in range(nfold)
        ]
    else:
        if len(fixed_groups) != nfold:
            raise ValueError("Sai số nhóm trong bảng chia cố định")

        groups = [set(group) for group in fixed_groups]
        all_fixed = set().union(*groups)

        assert available.issubset(all_fixed)
        assert sum(len(group) for group in groups) == len(all_fixed)

    seen = np.zeros(len(pool), dtype=np.int64)

    for fold, held in enumerate(groups):
        is_test = np.isin(family[pool], list(held))

        test = pool[is_test]
        train = pool[~is_test]

        # Loại câu trùng giữa học và thử theo filename.
        train = train[
            ~np.isin(filename[train], np.unique(filename[test]))
        ]

        if len(train) == 0 or len(test) == 0:
            raise ValueError(
                f"Nhóm {fold + 1}/{nfold} có tập học hoặc thử rỗng"
            )

        assert set(family[train]).isdisjoint(set(family[test]))
        assert set(filename[train]).isdisjoint(set(filename[test]))
        assert set(family[test]) == held.intersection(available)
        assert set(family[train]).isdisjoint(held)

        if fixed_groups is None:
            assert set(family[test]) == held

        seen += is_test.astype(np.int64)

        # held vẫn chứa các họ thuộc nhóm ngoài cố định
        # dù một họ đã mất hết lượt sau khi lọc điểm.
        yield fold, train, test, held

    assert np.all(seen == 1)


def khoi_pca(embedding, row_ids, train, test, n_components):
    if min(len(train), embedding.shape[1]) < n_components:
        raise ValueError(
            f"Không đủ dữ liệu cho PCA {n_components} chiều"
        )

    # Mỗi lượt nghe có trọng số như nhau, kể cả khi trùng đoạn.
    x_train = np.asarray(
        embedding[row_ids[train]], dtype=np.float64
    )

    x_test = np.asarray(
        embedding[row_ids[test]], dtype=np.float64
    )

    if not np.isfinite(x_train).all() or not np.isfinite(x_test).all():
        raise ValueError("Embedding chứa NaN hoặc vô cực")

    scaler = StandardScaler(copy=False)

    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)

    pca = PCA(
        n_components=n_components,
        svd_solver="auto",
        whiten=False,
        random_state=SEED_PCA,
    )

    pca.fit(x_train)

    z_train = pca.transform(x_train)
    z_test = pca.transform(x_test)

    std = z_train.std(ddof=0)

    if not np.isfinite(std) or std <= 0:
        raise ValueError("Độ lệch chuẩn khối PCA không hợp lệ")

    return z_train / std, z_test / std


def auc_theo_mo_hinh(values):
    return {
        name: float(values[i])
        for i, name in enumerate(MODELS)
    }


def hieu_auc(values, comparisons=COMPARISONS):
    return {
        name: float(values[full] - values[base])
        for name, full, base in comparisons
    }


def bang_auc(values, comparisons=COMPARISONS):
    return {
        "AUC": auc_theo_mo_hinh(values),
        "hieu": hieu_auc(values, comparisons),
    }


class ThiNghiem:
    def __init__(
        self, d, m, audio, words, outer_groups, test_mode
    ):
        self.m = m
        self.audio = audio
        self.words = words
        self.outer_groups = outer_groups
        self.test_mode = test_mode
        self.history = LichSu(d, m)
        self.convergence = 0

        self.y = m["user_decision"].eq("real").to_numpy(
            dtype=np.int64
        )

        self.family = m["ho"].to_numpy()

        self.filename = pd.factorize(
            m["filename"], sort=True
        )[0]

        self.ai = m["_audio"].to_numpy(dtype=np.int64)
        self.wi = m["_word"].to_numpy(dtype=np.int64)

        self.scores = m[["mos", "do"]].to_numpy(
            dtype=np.float64
        )

        if not np.isfinite(self.scores).all():
            raise ValueError("Có lượt thiếu điểm trong tập mô hình")

        length = audio["L"][self.ai]

        chars = np.asarray(
            words["chu"][self.wi, :2], dtype=np.float64
        )

        if (
            not np.isfinite(length).all()
            or not np.isfinite(chars).all()
            or np.any(length < 0)
            or np.any(chars < 0)
        ):
            raise ValueError("L hoặc chu không hợp lệ")

        self.other = np.column_stack([
            np.log(length + 0.1),
            length,
            np.log1p(chars[:, 0]),
            chars[:, 0] / np.maximum(length, 0.3),
            chars[:, 1],
        ])

        assert self.other.shape == (len(m), 5)
        assert self.scores.shape == (len(m), 2)
        assert np.isfinite(self.other).all()

    def du_doan(self, train, test, held, c_lists):
        assert len(c_lists) == N_MODELS
        assert set(self.family[train]).isdisjoint(held)
        assert set(self.family[test]).issubset(held)

        assert set(self.filename[train]).isdisjoint(
            set(self.filename[test])
        )

        assert set(train).isdisjoint(set(test))

        for index in (train, test):
            if np.unique(self.y[index]).size != 2:
                raise ValueError("Nhóm chỉ có một lớp")

        history = self.history.dac_trung(
            train, held, self.test_mode
        )

        word_train, word_test = khoi_pca(
            self.words["e"], self.wi, train, test, 32
        )

        audio_train, audio_test = khoi_pca(
            self.audio["e"], self.ai, train, test, 128
        )

        base_train = np.column_stack([
            history[train], self.other[train], word_train
        ])

        base_test = np.column_stack([
            history[test], self.other[test], word_test
        ])

        # Hai cột điểm được đưa vào ở dạng thô.
        score_train = self.scores[train]
        score_test = self.scores[test]

        n5_train = np.column_stack([base_train, score_train])
        n5_test = np.column_stack([base_test, score_test])

        matrices = [
            # N2
            (base_train, base_test),

            # N4
            (
                np.column_stack([base_train, audio_train]),
                np.column_stack([base_test, audio_test]),
            ),

            # N5
            (n5_train, n5_test),

            # N6
            (
                np.column_stack([n5_train, audio_train]),
                np.column_stack([n5_test, audio_test]),
            ),
        ]

        dimensions = (42, 170, 44, 172)

        assert len(matrices) == N_MODELS

        for (xt, xv), dimension in zip(matrices, dimensions):
            assert xt.shape == (len(train), dimension)
            assert xv.shape == (len(test), dimension)
            assert np.isfinite(xt).all()
            assert np.isfinite(xv).all()

        if self.test_mode:
            for side in (0, 1):
                np.testing.assert_array_equal(
                    matrices[0][side], matrices[1][side][:, :42]
                )
                np.testing.assert_array_equal(
                    matrices[0][side], matrices[2][side][:, :42]
                )
                np.testing.assert_array_equal(
                    matrices[2][side], matrices[3][side][:, :44]
                )
                np.testing.assert_array_equal(
                    matrices[1][side][:, 42:],
                    matrices[3][side][:, 44:],
                )

            np.testing.assert_array_equal(
                matrices[2][0][:, 42:44], self.scores[train]
            )
            np.testing.assert_array_equal(
                matrices[2][1][:, 42:44], self.scores[test]
            )

        results = []

        for (xt, xv), candidates in zip(matrices, c_lists):
            assert len(candidates) > 0

            # Chuẩn hóa từng cột bằng tập học của đúng lần khớp này.
            standard = StandardScaler()

            xt = standard.fit_transform(xt)
            xv = standard.transform(xv)

            scores = []

            for c in candidates:
                model = LogisticRegression(
                    penalty="l2",
                    solver="lbfgs",
                    C=float(c),
                    max_iter=2000,
                    tol=1e-4,
                    fit_intercept=True,
                )

                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", ConvergenceWarning)
                    model.fit(xt, self.y[train])

                for w in caught:
                    if issubclass(w.category, ConvergenceWarning):
                        self.convergence += 1
                    else:
                        warnings.warn(str(w.message), w.category)

                assert np.array_equal(model.classes_, [0, 1])

                z = model.decision_function(xv)

                if not np.isfinite(z).all():
                    raise ValueError("Logit dự đoán không hữu hạn")

                scores.append(z)

            results.append(np.vstack(scores))

        assert len(results) == N_MODELS

        return results

    def chay(self):
        pool = np.arange(len(self.y))

        oof = np.full(
            (N_MODELS, len(pool)), np.nan, dtype=np.float64
        )

        seen = np.zeros(len(pool), dtype=np.int64)
        fold_id = np.zeros(len(pool), dtype=np.int64)
        folds = []

        outer = chia_nhom(
            pool,
            self.family,
            self.filename,
            N_OUTER,
            SEED_OUTER,
            fixed_groups=self.outer_groups,
        )

        for fold, train, test, held_outer in outer:
            print(
                f"Đang chạy nhóm ngoài {fold + 1}/{N_OUTER}",
                flush=True,
            )

            assert held_outer == set(self.outer_groups[fold])
            assert not np.any(seen[test])
            assert np.isnan(oof[:, test]).all()

            inner_auc = np.full(
                (N_INNER, N_MODELS, len(CS)), np.nan
            )

            inner = chia_nhom(
                train,
                self.family,
                self.filename,
                N_INNER,
                SEED_INNER,
            )

            for j, tr, va, held_inner in inner:
                held = held_outer | held_inner

                assert held_outer.isdisjoint(held_inner)
                assert set(self.family[tr]).isdisjoint(held)
                assert set(self.family[va]).isdisjoint(held_outer)

                assert set(self.filename[tr]).isdisjoint(
                    set(self.filename[test])
                )

                assert set(self.filename[va]).isdisjoint(
                    set(self.filename[test])
                )

                pred = self.du_doan(
                    tr, va, held, [CS] * N_MODELS
                )

                for model in range(N_MODELS):
                    assert pred[model].shape == (
                        len(CS), len(va)
                    )

                    for k in range(len(CS)):
                        inner_auc[j, model, k] = roc_auc_score(
                            self.y[va], pred[model][k]
                        )

            assert np.isfinite(inner_auc).all()

            means = inner_auc.mean(axis=0)

            # Chọn C riêng cho từng mô hình.
            # CS tăng dần, argmax lấy vị trí đầu khi bằng nhau.
            best = CS[np.argmax(means, axis=1)]

            assert best.shape == (N_MODELS,)
            assert np.isin(best, CS).all()

            pred = self.du_doan(
                train,
                test,
                held_outer,
                [[float(c)] for c in best],
            )

            for model in range(N_MODELS):
                assert pred[model].shape == (1, len(test))
                oof[model, test] = pred[model][0]

            seen[test] += 1
            fold_id[test] = fold + 1

            values = np.array([
                roc_auc_score(self.y[test], oof[model, test])
                for model in range(N_MODELS)
            ], dtype=np.float64)

            folds.append({
                "nhom": fold + 1,
                "ho_thu": sorted(held_outer),
                "ho_thu_co_luot": sorted(set(self.family[test])),
                "so_dong_hoc": int(len(train)),
                "so_dong_thu": int(len(test)),
                "so_dong_thu_duong": int(self.y[test].sum()),
                "so_dong_thu_am": int(
                    len(test) - self.y[test].sum()
                ),
                "C": {
                    name: float(best[i])
                    for i, name in enumerate(MODELS)
                },
                "AUC_trong_trung_binh": {
                    name: means[i].tolist()
                    for i, name in enumerate(MODELS)
                },
                **bang_auc(values),
            })

        assert len(folds) == N_OUTER
        assert np.all(seen == 1)
        assert np.isfinite(oof).all()
        assert np.all((fold_id >= 1) & (fold_id <= N_OUTER))

        for fold, held in enumerate(self.outer_groups):
            expected = np.isin(self.family, list(held))

            np.testing.assert_array_equal(
                fold_id == fold + 1, expected
            )

        return oof, fold_id, folds


def tao_auc_trong_so(y, score):
    y = np.asarray(y, dtype=np.int64)
    score = np.asarray(score, dtype=np.float64)

    assert y.ndim == score.ndim == 1
    assert len(y) == len(score)
    assert len(y) > 0
    assert np.isin(y, [0, 1]).all()
    assert np.isfinite(score).all()

    # Sắp xếp một lần, gom các điểm bằng nhau thành một nhóm.
    order = np.argsort(score, kind="stable")
    sorted_score = score[order]
    labels = y[order]

    starts = np.r_[
        0,
        np.flatnonzero(
            sorted_score[1:] != sorted_score[:-1]
        ) + 1,
    ]

    def auc(weights):
        w = weights[order]

        pos = np.add.reduceat(w * labels, starts)
        neg = np.add.reduceat(w, starts) - pos

        npos = pos.sum()
        nneg = neg.sum()

        if npos == 0 or nneg == 0:
            return np.nan

        # Mỗi cặp đúng thứ tự được 1, mỗi cặp hòa được 0,5.
        twice_wins = np.dot(
            pos.astype(np.float64),
            (2 * np.cumsum(neg) - neg).astype(np.float64),
        )

        return float(
            twice_wins / (2.0 * float(npos) * float(nneg))
        )

    return auc


def kiem_tra_auc():
    rng = np.random.default_rng(123)

    for _ in range(100):
        y = rng.integers(0, 2, size=150)
        z = rng.integers(-4, 5, size=150).astype(float)
        w = rng.integers(0, 8, size=150)

        if np.unique(y[w > 0]).size < 2:
            continue

        fast = tao_auc_trong_so(y, z)(w)
        ref = roc_auc_score(y, z, sample_weight=w)

        np.testing.assert_allclose(
            fast, ref, rtol=1e-13, atol=1e-13
        )

    y = np.array([0, 1, 0, 1])
    w = np.array([2, 3, 4, 5])

    assert tao_auc_trong_so(y, np.zeros(4))(w) == 0.5

    assert np.isnan(
        tao_auc_trong_so(y, np.arange(4))(
            np.array([1, 0, 1, 0])
        )
    )


class AUCTrongCongCu:
    """
    Chọn công cụ đủ điều kiện một lần trên tập lượt phân tích.

    Với mỗi mẫu bootstrap:
      - Tính AUC từng công cụ bằng trọng số người nghe.
      - Tính số cặp dương-âm có trọng số người nghe.
      - Nhân số cặp với số lần rút họ đúng một lần.
      - Lấy trung bình AUC công cụ theo trọng số cặp đó.
    """

    def __init__(self, m, y, oof, family_codes):
        self.groups = []
        self.total_pairs = 0
        self.n_rows = 0

        assert np.array_equal(
            m.index.to_numpy(), np.arange(len(m))
        )

        assert oof.shape == (N_MODELS, len(y))
        assert len(family_codes) == len(y)

        for attack, group in m.groupby("attack_id", sort=True):
            idx = group.index.to_numpy(dtype=np.int64)

            labels = y[idx]
            positives = int(labels.sum())
            negatives = len(idx) - positives

            if (
                positives < MIN_POS_TOOL
                or negatives < MIN_NEG_TOOL
            ):
                continue

            family_ids = np.unique(family_codes[idx])

            if len(family_ids) != 1:
                raise ValueError(
                    f"Công cụ {attack!r} thuộc nhiều họ"
                )

            assert group["ho"].nunique() == 1

            functions = [
                tao_auc_trong_so(labels, oof[model, idx])
                for model in range(N_MODELS)
            ]

            self.groups.append({
                "attack_id": attack,
                "idx": idx,
                "family": int(family_ids[0]),
                "labels": labels,
                "functions": functions,
            })

            self.total_pairs += positives * negatives
            self.n_rows += len(idx)

    def tinh(self, person_weights, family_weights):
        total_weight = 0.0
        weighted = np.zeros(N_MODELS, dtype=np.float64)

        for group in self.groups:
            multiplicity = int(family_weights[group["family"]])

            if multiplicity == 0:
                continue

            idx = group["idx"]

            # Chỉ trọng số người xuất hiện trong AUC từng công cụ
            # và trong hai tổng dương, âm.
            w = person_weights[idx]
            labels = group["labels"]

            npos = int(np.dot(w, labels))
            nneg = int(w.sum()) - npos

            if npos == 0 or nneg == 0:
                continue

            pair_count = float(npos) * float(nneg)

            # Số lần rút họ chỉ xuất hiện tại phép nhân này.
            tool_weight = multiplicity * pair_count

            values = np.array([
                func(w) for func in group["functions"]
            ], dtype=np.float64)

            assert np.isfinite(values).all()

            weighted += tool_weight * values
            total_weight += tool_weight

        if total_weight == 0:
            return None

        return weighted / total_weight

    def ket_qua_diem(self, n_rows, n_families):
        values = self.tinh(
            np.ones(n_rows, dtype=np.int64),
            np.ones(n_families, dtype=np.int64),
        )

        result = {
            "nguong_duong": MIN_POS_TOOL,
            "nguong_am": MIN_NEG_TOOL,
            "so_cong_cu_du_dieu_kien": int(len(self.groups)),
            "so_dong_du_dieu_kien": int(self.n_rows),
            "so_cap_duong_am": int(self.total_pairs),
        }

        if values is None:
            assert self.total_pairs == 0

            result.update({
                "AUC": {name: None for name in MODELS},
                "hieu": {
                    name: None
                    for name, _, _ in WITHIN_COMPARISONS
                },
            })
        else:
            result.update(
                bang_auc(values, WITHIN_COMPARISONS)
            )

        return result


def kiem_tra_auc_cong_cu():
    # Dữ liệu kiểm tra có hai họ, một họ có hai công cụ.
    # Số lần rút họ khác nhau để phát hiện việc nhân bình phương.
    rng = np.random.default_rng(456)

    attacks = np.repeat(["a", "b", "c"], 60)
    families = np.repeat([0, 0, 1], 60)

    y = np.tile(
        np.array([0, 1], dtype=np.int64), 90
    )

    oof = rng.integers(
        -5, 6, size=(N_MODELS, len(y))
    ).astype(np.float64)

    m = pd.DataFrame({
        "attack_id": attacks,
        "ho": families.astype(str),
    })

    calc = AUCTrongCongCu(m, y, oof, families)

    assert len(calc.groups) == 3
    assert calc.total_pairs == 3 * 30 * 30

    for _ in range(25):
        person_weights = rng.integers(
            0, 5, size=len(y), dtype=np.int64
        )
        family_weights = np.array([3, 1], dtype=np.int64)

        fast = calc.tinh(person_weights, family_weights)

        numerator = np.zeros(N_MODELS, dtype=np.float64)
        denominator = 0.0

        for attack in ["a", "b", "c"]:
            idx = np.flatnonzero(attacks == attack)

            labels = y[idx]
            w = person_weights[idx]
            family = int(families[idx[0]])

            npos = int(w[labels == 1].sum())
            nneg = int(w[labels == 0].sum())

            if npos == 0 or nneg == 0:
                continue

            pairs = npos * nneg
            weight = family_weights[family] * pairs

            for model in range(N_MODELS):
                numerator[model] += weight * roc_auc_score(
                    labels,
                    oof[model, idx],
                    sample_weight=w,
                )

            denominator += weight

        assert denominator > 0
        assert fast is not None

        np.testing.assert_allclose(
            fast,
            numerator / denominator,
            rtol=1e-13,
            atol=1e-13,
        )

    assert calc.tinh(
        np.zeros(len(y), dtype=np.int64),
        np.ones(2, dtype=np.int64),
    ) is None

    assert calc.tinh(
        np.ones(len(y), dtype=np.int64),
        np.zeros(2, dtype=np.int64),
    ) is None


def khoang_95(differences, comparisons):
    assert differences.shape == (N_BOOT, len(comparisons))
    assert np.isfinite(differences).all()

    limits = np.quantile(
        differences,
        [0.025, 0.975],
        axis=0,
        method="linear",
    )

    return {
        name: {
            "can_duoi_95": float(limits[0, i]),
            "can_tren_95": float(limits[1, i]),
        }
        for i, (name, _, _) in enumerate(comparisons)
    }


def bootstrap(m, y, oof):
    f, f_values = pd.factorize(
        m["ho"].to_numpy(), sort=True
    )

    u, u_values = pd.factorize(
        m["uid"].to_numpy(), sort=True
    )

    nf = len(f_values)
    nu = len(u_values)

    assert nf > 0 and nu > 0
    assert np.all(f >= 0) and np.all(u >= 0)
    assert oof.shape == (N_MODELS, len(y))
    assert np.isfinite(oof).all()

    pooled_functions = [
        tao_auc_trong_so(y, oof[model])
        for model in range(N_MODELS)
    ]

    ones = np.ones(len(y), dtype=np.int64)

    for model, func in enumerate(pooled_functions):
        np.testing.assert_allclose(
            func(ones),
            roc_auc_score(y, oof[model]),
            rtol=1e-13,
            atol=1e-13,
        )

    within_calc = AUCTrongCongCu(m, y, oof, f)
    within = within_calc.ket_qua_diem(len(y), nf)
    has_within = len(within_calc.groups) > 0

    if has_within:
        # Đối chiếu ước lượng điểm với cách tính trực tiếp cũ.
        weighted = np.zeros(N_MODELS, dtype=np.float64)
        total_pairs = 0

        for group in within_calc.groups:
            idx = group["idx"]

            positives = int(y[idx].sum())
            negatives = len(idx) - positives
            pairs = positives * negatives

            total_pairs += pairs

            for model in range(N_MODELS):
                weighted[model] += pairs * roc_auc_score(
                    y[idx], oof[model, idx]
                )

        assert total_pairs == within_calc.total_pairs

        np.testing.assert_allclose(
            weighted / total_pairs,
            np.array([within["AUC"][name] for name in MODELS]),
            rtol=1e-13,
            atol=1e-13,
        )

    rng = np.random.default_rng(SEED_BOOT)

    pooled_differences = np.full(
        (N_BOOT, len(COMPARISONS)), np.nan
    )

    within_differences = np.full(
        (N_BOOT, len(WITHIN_COMPARISONS)), np.nan
    )

    valid_pooled = 0
    rejected_pooled = 0

    valid_within = 0
    rejected_within = 0

    draws = 0

    while (
        valid_pooled < N_BOOT
        or (has_within and valid_within < N_BOOT)
    ):
        # Rút độc lập nf họ và nu người, có hoàn lại.
        wf = np.bincount(
            rng.integers(0, nf, size=nf), minlength=nf
        ).astype(np.int64)

        wu = np.bincount(
            rng.integers(0, nu, size=nu), minlength=nu
        ).astype(np.int64)

        draws += 1

        assert wf.sum() == nf
        assert wu.sum() == nu

        person_weights = wu[u]

        # Các mô hình và các hiệu dùng cùng một lần rút.
        if valid_pooled < N_BOOT:
            row_weights = wf[f] * person_weights

            values = np.array([
                func(row_weights) for func in pooled_functions
            ], dtype=np.float64)

            if np.isfinite(values).all():
                for k, (_, full, base) in enumerate(COMPARISONS):
                    pooled_differences[valid_pooled, k] = (
                        values[full] - values[base]
                    )

                valid_pooled += 1
            else:
                rejected_pooled += 1

                if rejected_pooled > 100000:
                    raise RuntimeError(
                        "Quá nhiều mẫu bootstrap gộp mất một lớp"
                    )

        if has_within and valid_within < N_BOOT:
            # Truyền riêng trọng số người và trọng số họ.
            values = within_calc.tinh(person_weights, wf)

            if values is not None:
                assert np.isfinite(values).all()

                for k, (_, full, base) in enumerate(
                    WITHIN_COMPARISONS
                ):
                    within_differences[valid_within, k] = (
                        values[full] - values[base]
                    )

                valid_within += 1
            else:
                rejected_within += 1

                if rejected_within > 100000:
                    raise RuntimeError(
                        "Quá nhiều mẫu bootstrap không còn cặp "
                        "dương-âm trong cùng công cụ"
                    )

    assert valid_pooled == N_BOOT
    assert np.isfinite(pooled_differences).all()

    pooled_ci = {
        "so_lan": int(valid_pooled),
        "seed": SEED_BOOT,
        "so_lan_rut_lai_do_mat_lop": int(rejected_pooled),
        "khoang_95": khoang_95(
            pooled_differences, COMPARISONS
        ),
    }

    if has_within:
        assert valid_within == N_BOOT
        assert np.isfinite(within_differences).all()

        within_ci = {
            "so_lan": int(valid_within),
            "seed": SEED_BOOT,
            "so_lan_rut_lai_do_khong_con_cap": int(
                rejected_within
            ),
            "khoang_95": khoang_95(
                within_differences, WITHIN_COMPARISONS
            ),
        }
    else:
        within_ci = {
            "so_lan": 0,
            "seed": SEED_BOOT,
            "so_lan_rut_lai_do_khong_con_cap": 0,
            "khoang_95": {
                name: None
                for name, _, _ in WITHIN_COMPARISONS
            },
        }

    within["bootstrap_hieu"] = within_ci

    metadata = {
        "so_ho_rut_moi_lan": int(nf),
        "so_nguoi_rut_moi_lan": int(nu),
        "tong_so_lan_rut": int(draws),
        "phan_vi": [0.025, 0.975],
        "noi_suy": "linear",
    }

    return pooled_ci, within, metadata


def mo_ta_diem(m, y):
    mos = m["mos"].to_numpy(dtype=np.float64)
    do = m["do"].to_numpy(dtype=np.float64)

    assert len(mos) == len(do) == len(y)
    assert np.isfinite(mos).all()
    assert np.isfinite(do).all()
    assert np.unique(y).size == 2

    # AUC trực tiếp với nhãn real = 1.
    # Giữ nguyên chiều của cả hai cột điểm.
    auc_mos = float(roc_auc_score(y, mos))
    auc_do = float(roc_auc_score(y, do))

    # Spearman là tương quan Pearson của hai vector hạng.
    # Các giá trị bằng nhau được gán hạng trung bình.
    rank_mos = pd.Series(mos).rank(
        method="average"
    ).to_numpy(dtype=np.float64)

    rank_do = pd.Series(do).rank(
        method="average"
    ).to_numpy(dtype=np.float64)

    if np.ptp(rank_mos) == 0 or np.ptp(rank_do) == 0:
        rho = None
    else:
        rho = float(np.corrcoef(rank_mos, rank_do)[0, 1])

        if not np.isfinite(rho):
            raise ValueError("Tương quan hạng không hữu hạn")

    return {
        "don_vi": "luot",
        "so_luot": int(len(y)),
        "nhan_duong": "real",
        "AUC_mos": auc_mos,
        "AUC_do": auc_do,
        "tuong_quan_hang_Spearman_mos_do": rho,
    }


def luu_du_doan(path, m, y, fold_id, oof):
    n = len(m)

    assert y.shape == (n,)
    assert fold_id.shape == (n,)
    assert oof.shape == (N_MODELS, n)
    assert np.isfinite(oof).all()
    assert np.isin(y, [0, 1]).all()
    assert np.all((fold_id >= 1) & (fold_id <= N_OUTER))

    # Ép về Unicode để đọc lại được với allow_pickle=False.
    fields = {
        "y": np.asarray(y, dtype=np.int64),
        "uid": np.asarray(m["uid"].tolist(), dtype=str),
        "attack_id": np.asarray(
            m["attack_id"].tolist(), dtype=str
        ),
        "filename": np.asarray(
            m["filename"].tolist(), dtype=str
        ),
        "nhom": np.asarray(fold_id, dtype=np.int64),
    }

    for i, name in enumerate(MODELS):
        fields[f"logit_{name}"] = np.asarray(
            oof[i], dtype=np.float64
        )

    assert len(fields) == 9

    for value in fields.values():
        assert value.shape == (n,)
        assert value.dtype.kind != "O"

    np.savez_compressed(path, **fields)

    # Kiểm tra trực tiếp tệp vừa ghi.
    with np.load(path, allow_pickle=False) as saved:
        assert set(saved.files) == set(fields)

        for name, expected in fields.items():
            np.testing.assert_array_equal(saved[name], expected)


def lam_tron_json(value):
    if isinstance(value, dict):
        return {
            str(k): lam_tron_json(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [lam_tron_json(v) for v in value]

    if isinstance(value, np.ndarray):
        return lam_tron_json(value.tolist())

    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    if isinstance(value, (int, np.integer)):
        return int(value)

    if isinstance(value, (float, np.floating)):
        value = float(value)

        if not np.isfinite(value):
            raise ValueError("JSON chứa số không hữu hạn")

        rounded = round(value, 5)
        return 0.0 if rounded == 0 else rounded

    return value


def tao_du_lieu_thu(root):
    rng = np.random.default_rng(2026)

    csv_dir = root / "bang"
    npz_dir = root / "dac_trung" / "en"

    csv_dir.mkdir(parents=True)
    npz_dir.mkdir(parents=True)

    tools = list(DEV.values()) + [
        f"tool_{i:02d}" for i in range(2, 22)
    ]

    family_table = pd.DataFrame({
        "attack_id": tools,
        "ho": [f"ho_{i % 20:02d}" for i in range(len(tools))],
        "ly_do": ["du lieu thu"] * len(tools),
    })

    family_table.to_csv(csv_dir / "vo_ho.csv", index=False)

    keys = []
    lengths = []
    s_values = []
    audio = []
    words = []
    chars = []
    rows = []

    users = [f"u{i:03d}" for i in range(96)]
    bias = rng.normal(0, 0.55, size=len(users))

    def add(uid, attack, filename, truth, decision):
        rows.append({
            "uid": uid,
            "attack_id": attack,
            "filename": filename,
            "true_label": truth,
            "user_decision": decision,
            "ml_decision": rng.choice(["fake", "real"]),
        })

    for i, attack in enumerate(tools):
        folder = attack.upper().replace("_", "-")

        for j in range(16):
            filename = (
                "shared.wav" if j == 0
                else f"clip_{i:02d}_{j:02d}.wav"
            )

            keys.append(f"fake/en/{folder}/{filename}")

            length = rng.uniform(0.2, 12.0)
            lengths.append(length)
            s_values.append(int(rng.integers(0, 3)))

            a = rng.normal(size=144)
            w = rng.normal(size=384)

            audio.append(a)
            words.append(w)

            count = int(length * rng.uniform(6, 15))
            chars.append([count, int(rng.integers(0, 8)), 0])

            for r in range(6):
                user_index = (i * 13 + j * 6 + r) % len(users)
                uid = users[user_index]

                z = (
                    -0.1
                    + bias[user_index]
                    + 0.55 * a[0]
                    + 0.25 * w[0]
                    - 0.03 * length
                )

                p = 1.0 / (1.0 + np.exp(-z))
                decision = "real" if rng.random() < p else "fake"

                add(uid, attack, filename, "fake", decision)

                # Cặp lặp lại với quyết định khác.
                if j == 2 and r == 0:
                    opposite = "fake" if decision == "real" else "real"
                    add(uid, attack, filename, "fake", opposite)

    for uid in users:
        for j in range(8):
            decision = "real" if rng.random() < 0.8 else "fake"
            add(uid, "human", f"real_{j}.wav", "real", decision)

        for j, attack in enumerate([
            *DEV.keys(), "InTheWild", "ASVSpoof5-test"
        ]):
            add(
                uid, attack, f"extra_{j}.wav", "fake",
                rng.choice(["real", "fake"]),
            )

        # Có họ nhưng không có đặc trưng âm thanh.
        add(uid, tools[0], "missing.wav", "fake", "real")

    d = pd.DataFrame(rows)

    d = d.iloc[rng.permutation(len(d))].reset_index(drop=True)

    # Hai lượt liên tiếp của mỗi người có cùng rounds_played.
    d["rounds_played"] = (
        d.groupby("uid", sort=False).cumcount() // 2 + 1
    )

    d.to_csv(csv_dir / "data.csv", index=False)

    np.savez(
        npz_dir / "tieng.npz",
        k=np.asarray(keys),
        L=np.asarray(lengths),
        s=np.asarray(s_values),
        e=np.asarray(audio, dtype=np.float32),
    )

    # Đảo thứ tự để kiểm tra việc ghép độc lập bằng khóa.
    order = rng.permutation(len(keys))

    np.savez(
        npz_dir / "loi.npz",
        k=np.asarray(keys)[order],
        e=np.asarray(words, dtype=np.float32)[order],
        chu=np.asarray(chars)[order],
    )

    # Dùng bộ sinh riêng để giữ nguyên dữ liệu thử của phép cũ.
    rng_score = np.random.default_rng(2027)
    score_rows = []

    for i, key in enumerate(keys):
        row = {
            "k": key,
            "trang_thai": "ok",
            "L": lengths[i],
            "sr": 16000,
            "mos": float(rng_score.uniform(1.0, 5.0)),
            "do": float(rng_score.uniform(0.0, 1.0)),
        }

        for j in range(12):
            row[f"tc{j}"] = float(rng_score.normal())

        score_rows.append(row)

    # Các dạng thiếu điểm, gồm cả trường hợp thiếu hai cột.
    score_rows[3]["mos"] = ""
    score_rows[19]["do"] = "nan"
    score_rows[37]["mos"] = "nan"
    score_rows[37]["do"] = ""
    score_rows[65]["mos"] = ""
    score_rows[104]["do"] = "nan"

    # Các cột không dùng trong mô hình có thể thiếu.
    score_rows[8]["tc4"] = ""
    score_rows[9]["tc7"] = "nan"

    # Một khóa âm thanh hoàn toàn vắng trong CSV điểm.
    del score_rows[150]

    # Vài đoạn chỉ có trong diem_doan.csv.
    for j in range(3):
        row = {
            "k": f"fake/en/EXTRA-TOOL/extra_{j}.wav",
            "trang_thai": "ok",
            "L": float(rng_score.uniform(0.2, 12.0)),
            "sr": 16000,
            "mos": float(rng_score.uniform(1.0, 5.0)),
            "do": float(rng_score.uniform(0.0, 1.0)),
        }

        for k in range(12):
            row[f"tc{k}"] = float(rng_score.normal())

        score_rows.append(row)

    score_table = pd.DataFrame(score_rows)

    score_table = score_table.iloc[
        rng_score.permutation(len(score_table))
    ].reset_index(drop=True)

    score_table.to_csv(
        csv_dir / "diem_doan.csv",
        index=False,
        encoding="utf-8",
    )


def kiem_tra_chia_co_dinh(m_old, outer_groups):
    # Đối chiếu với chính cách chia của phép cũ.
    family = m_old["ho"].to_numpy()
    filename = pd.factorize(m_old["filename"], sort=True)[0]
    pool = np.arange(len(m_old))

    old_folds = chia_nhom(
        pool, family, filename, N_OUTER, SEED_OUTER
    )

    for fold, _, _, held in old_folds:
        assert held == set(outer_groups[fold])

    # Kiểm tra trường hợp một họ mất hết lượt sau lọc.
    # Trong dữ liệu --thu, mỗi nhóm ngoài có ít nhất hai họ.
    removed = sorted(outer_groups[0])[0]

    smaller = m_old.loc[
        m_old["ho"] != removed
    ].reset_index(drop=True)

    family_small = smaller["ho"].to_numpy()

    filename_small = pd.factorize(
        smaller["filename"], sort=True
    )[0]

    fixed = chia_nhom(
        np.arange(len(smaller)),
        family_small,
        filename_small,
        N_OUTER,
        SEED_OUTER,
        fixed_groups=outer_groups,
    )

    for fold, train, test, held in fixed:
        assert held == set(outer_groups[fold])
        assert set(family_small[train]).isdisjoint(held)

        expected = np.flatnonzero(
            np.isin(family_small, list(outer_groups[fold]))
        )

        np.testing.assert_array_equal(test, expected)


def thuc_hien(root, output, trusted, test_mode):
    start = time.perf_counter()

    d, m_old, audio, words = doc_du_lieu(root, trusted)

    # Cố định bảng họ trước khi đọc và lọc điểm.
    outer_groups = bang_nhom_ngoai(m_old)

    if test_mode:
        kiem_tra_auc()
        kiem_tra_auc_cong_cu()

        assert len(m_old) == 22 * 16 * 6
        assert m_old["_audio"].nunique() == 22 * 16
        assert m_old["attack_id"].nunique() == 22
        assert m_old["ho"].nunique() == 20
        assert m_old["uid"].nunique() == 96
        assert not m_old["attack_id"].isin(DEV).any()
        assert not m_old["filename"].eq("missing.wav").any()

        kiem_tra_chia_co_dinh(m_old, outer_groups)

    scores, present, score_info = doc_diem(root, audio)

    m, coverage = loc_du_diem(m_old, scores, present)

    if test_mode:
        missing_ids = {3, 19, 37, 65, 104, 150}

        assert score_info["so_khoa_bo_qua"] == 3
        assert coverage["so_doan_khong_co_khoa_csv"] == 1
        assert coverage["so_doan_thieu_diem"] == len(missing_ids)
        assert len(m) == (22 * 16 - len(missing_ids)) * 6

        assert set(m["_audio"]).isdisjoint(missing_ids)

        assert 8 in set(m["_audio"])
        assert 9 in set(m["_audio"])

        assert len(d) > len(m_old) > len(m)

        np.testing.assert_array_equal(
            m["_row"].to_numpy(),
            m_old.loc[
                ~m_old["_audio"].isin(missing_ids), "_row"
            ].to_numpy(),
        )

        np.testing.assert_array_equal(
            m[["mos", "do"]].to_numpy(),
            scores[m["_audio"].to_numpy(dtype=np.int64)],
        )

    s = audio["s"].reshape(-1)

    if len(s) != len(audio["k"].reshape(-1)):
        raise ValueError("s phải có một giá trị mỗi đoạn")

    freq = Counter(thanh_chu(x) for x in s)

    experiment = ThiNghiem(
        d, m, audio, words, outer_groups, test_mode
    )

    oof, fold_id, folds = experiment.chay()
    y = experiment.y

    assert len(y) == len(m)
    assert oof.shape == (N_MODELS, len(m))
    assert np.isfinite(oof).all()

    pooled_values = np.array([
        roc_auc_score(y, oof[model])
        for model in range(N_MODELS)
    ], dtype=np.float64)

    pooled = bang_auc(pooled_values)

    fold_values = np.array([
        [fold["AUC"][name] for name in MODELS]
        for fold in folds
    ], dtype=np.float64)

    assert fold_values.shape == (N_OUTER, N_MODELS)
    assert np.isfinite(fold_values).all()

    # Mỗi nhóm ngoài có trọng số bằng nhau trong trung bình này.
    mean_fold = bang_auc(fold_values.mean(axis=0))

    for name, full, base in COMPARISONS:
        np.testing.assert_allclose(
            mean_fold["hieu"][name],
            np.mean(fold_values[:, full] - fold_values[:, base]),
            rtol=1e-13,
            atol=1e-13,
        )

    descriptive = mo_ta_diem(m, y)

    print(
        f"Đang chạy bootstrap {N_BOOT} lần",
        flush=True,
    )

    pooled_ci, within, bootstrap_info = bootstrap(m, y, oof)

    if test_mode:
        assert len(folds) == N_OUTER
        assert pooled_ci["so_lan"] == N_BOOT
        assert within["so_cong_cu_du_dieu_kien"] > 0
        assert within["bootstrap_hieu"]["so_lan"] == N_BOOT

        assert set(pooled["AUC"]) == set(MODELS)
        assert set(within["AUC"]) == set(MODELS)

        assert set(pooled_ci["khoang_95"]) == {
            name for name, _, _ in COMPARISONS
        }

        assert set(within["bootstrap_hieu"]["khoang_95"]) == {
            name for name, _, _ in WITHIN_COMPARISONS
        }

        for ci_table in [
            pooled_ci["khoang_95"],
            within["bootstrap_hieu"]["khoang_95"],
        ]:
            for limits in ci_table.values():
                assert limits is not None
                assert -1.0 <= limits["can_duoi_95"] <= 1.0
                assert -1.0 <= limits["can_tren_95"] <= 1.0
                assert (
                    limits["can_duoi_95"]
                    <= limits["can_tren_95"]
                )

    output.mkdir(parents=True, exist_ok=True)

    prediction_path = output / "du_doan_doc_lap.npz"

    luu_du_doan(
        prediction_path, m, y, fold_id, oof
    )

    result = {
        "che_do_thu": bool(test_mode),
        "so_sanh_chinh": "N6-N5",
        "phien_ban": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "dem": {
            "so_dong_goc": int(len(d)),
            "so_dong_phep_cu": int(len(m_old)),
            "so_dong_dung": int(len(m)),
            "so_dong_duong": int(y.sum()),
            "so_dong_am": int(len(y) - y.sum()),
            "so_doan": int(m["_audio"].nunique()),
            "so_filename": int(m["filename"].nunique()),
            "so_cong_cu": int(m["attack_id"].nunique()),
            "so_ho_phep_cu": int(m_old["ho"].nunique()),
            "so_ho": int(m["ho"].nunique()),
            "so_nguoi": int(m["uid"].nunique()),
        },
        "diem_doan_csv": score_info,
        "do_phu_diem": coverage,
        "s_trong_toan_bo_tieng_npz": {
            "so_gia_tri_khac_nhau": len(freq),
            "tan_suat": dict(sorted(freq.items())),
        },
        "mo_hinh": {
            "N2": {
                "so_cot": 42,
                "mos_do": False,
                "am_thanh": False,
            },
            "N4": {
                "so_cot": 170,
                "mos_do": False,
                "am_thanh": True,
            },
            "N5": {
                "so_cot": 44,
                "mos_do": True,
                "am_thanh": False,
            },
            "N6": {
                "so_cot": 172,
                "mos_do": True,
                "am_thanh": True,
            },
        },
        "luoi_C": CS.tolist(),
        "seed_PCA": SEED_PCA,
        "seed_nhom_ngoai": SEED_OUTER,
        "seed_nhom_trong": SEED_INNER,
        "so_nhom_ngoai": N_OUTER,
        "so_nhom_trong": N_INNER,
        "bang_ho_nhom_ngoai": {
            str(fold + 1): sorted(group)
            for fold, group in enumerate(outer_groups)
        },
        "AUC_gop": pooled,
        "AUC_trung_binh_10_nhom": mean_fold,
        "khoang_95_hieu_AUC_gop": pooled_ci,
        "AUC_trong_cung_cong_cu": within,
        "bootstrap": bootstrap_info,
        "mo_ta_diem": descriptive,
        "cac_nhom_ngoai": folds,
        "so_canh_bao_hoi_tu": int(experiment.convergence),
        "tep_du_doan": prediction_path.name,
        "thoi_gian_giay": round(time.perf_counter() - start, 3),
    }

    path = output / "ket_qua.json"

    # Tệp JSON giữ độ chính xác của các ước lượng.
    content = json.dumps(
        result,
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )

    path.write_text(content + "\n", encoding="utf-8")

    print(content)
    print(f"\nĐã ghi {path.resolve()}")
    print(f"Đã ghi {prediction_path.resolve()}")

    # Một dòng JSON gọn duy nhất, làm tròn mọi số thực đến 5 chữ số.
    summary = json.dumps(
        lam_tron_json(result),
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )

    assert "\n" not in summary
    assert "\r" not in summary

    print("TOM " + summary, flush=True)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Kiểm tra độc lập N2, N4, N5, N6 "
            "bằng nested CV theo họ."
        )
    )

    parser.add_argument(
        "--vao", type=Path,
        help="Thư mục dữ liệu vào",
    )

    parser.add_argument(
        "--ra", type=Path, default=Path("ket_qua"),
        help="Thư mục kết quả",
    )

    parser.add_argument(
        "--thu", action="store_true",
        help="Tạo dữ liệu giả và chạy toàn bộ phép kiểm tra",
    )

    parser.add_argument(
        "--tin-npz", action="store_true",
        help="Cho phép đọc mảng object từ NPZ đáng tin cậy",
    )

    args = parser.parse_args()

    if not __debug__:
        parser.error("Không chạy với -O vì cần các assert chống rò rỉ")

    if args.thu:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tao_du_lieu_thu(root)
            thuc_hien(root, args.ra, False, True)
    else:
        if args.vao is None:
            parser.error("Cần --vao hoặc --thu")

        if not args.vao.is_dir():
            parser.error(f"Không tìm thấy thư mục {args.vao}")

        thuc_hien(args.vao, args.ra, args.tin_npz, False)


if __name__ == "__main__":
    main()
