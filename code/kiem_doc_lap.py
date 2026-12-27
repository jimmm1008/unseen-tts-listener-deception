#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Lưu thành kiem_tra.py

Chạy thử:
    python kiem_tra.py --thu --ra ket_qua_thu

Chạy dữ liệu thật:
    python kiem_tra.py --vao du_lieu --ra ket_qua

Nếu NPZ chứa mảng object và nguồn dữ liệu đáng tin cậy:
    python kiem_tra.py --vao du_lieu --ra ket_qua --tin-npz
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
            raise ValueError(f"Tên rỗng sau chuẩn hóa trong {source}: {name!r}")
        if key in seen and seen[key] != name:
            raise ValueError(
                f"Đụng tên trong {source}: {seen[key]!r} và {name!r}"
            )
        seen[key] = name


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
        parts = thanh_chu(raw).replace("\\", "/").split("/")
        if len(parts) < 2 or parts[:2] != ["fake", "en"]:
            continue
        if len(parts) != 4:
            raise ValueError(f"Khóa sai định dạng: {raw!r}")

        folder, filename = parts[2:]
        folders.add(folder)
        key = (chuan_ten(folder), filename)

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
    if len(audio["L"]) != len(audio["index"]) and (
        len(audio["L"]) != len(audio["k"].reshape(-1))
    ):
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
        raise ValueError("Không còn dòng dùng được")

    assert not m.duplicated(
        ["uid", "attack_id", "filename"]
    ).any()

    return d, m, audio, words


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

    def dem(self, held):
        forbidden = self.fake & np.isin(
            self.family, list(held)
        )
        keep = ~forbidden

        # Kiểm tra trực tiếp các lượt được phép đóng góp.
        assert set(
            self.family[keep & self.fake]
        ).isdisjoint(held)

        events = self.events.copy()
        events[forbidden] = 0

        assert not np.any(events[forbidden])

        # prefix[i] chứa các lượt trước i, không gồm chính i.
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
            # Đối chiếu với phép đếm trực tiếp, không dùng prefix.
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

        return np.column_stack([
            logit[:, 0],
            logit[:, 0] * np.minimum(self.n, 20) / 20.0,
            np.log1p(self.n),
            logit[:, 1],
            logit[:, 2],
        ])


def chia_nhom(pool, family, filename, nfold, seed):
    families = np.unique(family[pool])
    if len(families) < nfold:
        raise ValueError(
            f"Chỉ có {len(families)} họ cho {nfold} nhóm"
        )

    shuffled = np.random.default_rng(seed).permutation(families)
    seen = np.zeros(len(pool), dtype=np.int64)

    for fold in range(nfold):
        held = set(shuffled[fold::nfold].tolist())
        is_test = np.isin(family[pool], list(held))
        test = pool[is_test]
        train = pool[~is_test]

        train = train[
            ~np.isin(filename[train], np.unique(filename[test]))
        ]

        if len(train) == 0 or len(test) == 0:
            raise ValueError("Nhóm học hoặc thử rỗng")

        assert set(family[train]).isdisjoint(set(family[test]))
        assert set(filename[train]).isdisjoint(set(filename[test]))
        assert set(family[test]) == held
        assert set(family[train]).isdisjoint(held)

        seen += is_test.astype(np.int64)
        yield fold, train, test, held

    assert np.all(seen == 1)


def khoi_pca(embedding, row_ids, train, test, n_components):
    if min(len(train), embedding.shape[1]) < n_components:
        raise ValueError(
            f"Không đủ dữ liệu cho PCA {n_components} chiều"
        )

    # Mỗi dòng nghe có trọng số như nhau, kể cả khi trùng đoạn.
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


class ThiNghiem:
    def __init__(self, d, m, audio, words, test_mode):
        self.m = m
        self.audio = audio
        self.words = words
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

    def du_doan(self, train, test, held, c_lists):
        assert set(self.family[train]).isdisjoint(held)
        assert set(self.family[test]).issubset(held)
        assert set(self.filename[train]).isdisjoint(
            set(self.filename[test])
        )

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

        assert base_train.shape[1] == 42

        matrices = [
            (base_train, base_test),
            (
                np.column_stack([base_train, audio_train]),
                np.column_stack([base_test, audio_test]),
            ),
        ]

        assert matrices[1][0].shape[1] == 170

        results = []

        for (xt, xv), candidates in zip(matrices, c_lists):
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

        return results

    def chay(self):
        pool = np.arange(len(self.y))
        oof = np.full((2, len(pool)), np.nan)
        seen = np.zeros(len(pool), dtype=int)
        folds = []

        outer = chia_nhom(
            pool, self.family, self.filename, 10, 0
        )

        for fold, train, test, held_outer in outer:
            print(f"Đang chạy nhóm ngoài {fold + 1}/10", flush=True)

            inner_auc = np.empty((4, 2, len(CS)))

            inner = chia_nhom(
                train, self.family, self.filename, 4, 1
            )

            for j, tr, va, held_inner in inner:
                held = held_outer | held_inner

                assert set(self.family[tr]).isdisjoint(held)
                assert set(self.filename[tr]).isdisjoint(
                    set(self.filename[test])
                )
                assert set(self.filename[va]).isdisjoint(
                    set(self.filename[test])
                )

                pred = self.du_doan(
                    tr, va, held, [CS, CS]
                )

                for model in range(2):
                    for k in range(len(CS)):
                        inner_auc[j, model, k] = roc_auc_score(
                            self.y[va], pred[model][k]
                        )

            means = inner_auc.mean(axis=0)

            # CS tăng dần, argmax lấy vị trí đầu khi bằng nhau.
            best = CS[np.argmax(means, axis=1)]

            pred = self.du_doan(
                train,
                test,
                held_outer,
                [[best[0]], [best[1]]],
            )

            for model in range(2):
                oof[model, test] = pred[model][0]

            seen[test] += 1

            auc0 = float(roc_auc_score(self.y[test], oof[0, test]))
            auc1 = float(roc_auc_score(self.y[test], oof[1, test]))

            folds.append({
                "nhom": fold + 1,
                "ho_thu": sorted(held_outer),
                "so_dong_hoc": int(len(train)),
                "so_dong_thu": int(len(test)),
                "C_moc": float(best[0]),
                "C_du": float(best[1]),
                "AUC_trong_trung_binh_moc": means[0].tolist(),
                "AUC_trong_trung_binh_du": means[1].tolist(),
                "AUC_moc": auc0,
                "AUC_du": auc1,
                "hieu": auc1 - auc0,
            })

        assert np.all(seen == 1)
        assert np.isfinite(oof).all()

        return oof, folds


def tao_auc_trong_so(y, score):
    # Sắp xếp một lần, gom các logit bằng nhau thành một nhóm.
    order = np.argsort(score, kind="stable")
    sorted_score = score[order]
    labels = y[order].astype(np.int64)

    starts = np.r_[
        0,
        np.flatnonzero(sorted_score[1:] != sorted_score[:-1]) + 1,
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

        return float(twice_wins / (2.0 * float(npos) * float(nneg)))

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


def bootstrap(y, oof, families, users):
    f, f_values = pd.factorize(families, sort=True)
    u, u_values = pd.factorize(users, sort=True)

    nf = len(f_values)
    nu = len(u_values)

    assert np.all(f >= 0) and np.all(u >= 0)

    auc0 = tao_auc_trong_so(y, oof[0])
    auc1 = tao_auc_trong_so(y, oof[1])

    ones = np.ones(len(y), dtype=np.int64)

    for model, func in enumerate([auc0, auc1]):
        np.testing.assert_allclose(
            func(ones),
            roc_auc_score(y, oof[model]),
            rtol=1e-13,
            atol=1e-13,
        )

    rng = np.random.default_rng(SEED_BOOT)

    differences = np.empty(N_BOOT, dtype=np.float64)
    valid = 0
    rejected = 0

    while valid < N_BOOT:
        wf = np.bincount(
            rng.integers(0, nf, size=nf), minlength=nf
        ).astype(np.int64)
        wu = np.bincount(
            rng.integers(0, nu, size=nu), minlength=nu
        ).astype(np.int64)

        weights = wf[f] * wu[u]

        a0 = auc0(weights)
        a1 = auc1(weights)

        if not np.isfinite(a0) or not np.isfinite(a1):
            rejected += 1
            if rejected > 100000:
                raise RuntimeError("Quá nhiều mẫu bootstrap mất một lớp")
            continue

        differences[valid] = a1 - a0
        valid += 1

    lo, hi = np.quantile(
        differences, [0.025, 0.975], method="linear"
    )

    return {
        "so_lan": N_BOOT,
        "seed": SEED_BOOT,
        "so_lan_rut_lai_do_mat_lop": rejected,
        "can_duoi_95": float(lo),
        "can_tren_95": float(hi),
    }


def so_sanh(a0, a1):
    return {
        "moc": float(a0),
        "du": float(a1),
        "hieu_du_tru_moc": float(a1 - a0),
    }


def auc_cung_cong_cu(m, y, oof):
    total_pairs = 0
    weighted = np.zeros(2, dtype=np.float64)
    eligible = 0
    n_rows = 0

    for _, group in m.groupby("attack_id", sort=True):
        idx = group.index.to_numpy()
        positives = int(y[idx].sum())
        negatives = len(idx) - positives

        if positives < 20 or negatives < 20:
            continue

        pairs = positives * negatives
        total_pairs += pairs
        eligible += 1
        n_rows += len(idx)

        for model in range(2):
            weighted[model] += pairs * roc_auc_score(
                y[idx], oof[model, idx]
            )

    result = {
        "so_cong_cu_du_dieu_kien": eligible,
        "so_dong_du_dieu_kien": n_rows,
        "so_cap_duong_am": total_pairs,
    }

    if total_pairs:
        result.update(so_sanh(*(weighted / total_pairs)))
    else:
        result.update({
            "moc": None,
            "du": None,
            "hieu_du_tru_moc": None,
        })

    return result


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


def thuc_hien(root, output, trusted, test_mode):
    start = time.perf_counter()

    d, m, audio, words = doc_du_lieu(root, trusted)

    if test_mode:
        kiem_tra_auc()
        assert len(m) == 22 * 16 * 6
        assert m["_audio"].nunique() == 22 * 16
        assert m["attack_id"].nunique() == 22
        assert m["ho"].nunique() == 20
        assert m["uid"].nunique() == 96
        assert not m["attack_id"].isin(DEV).any()
        assert not m["filename"].eq("missing.wav").any()

    s = audio["s"].reshape(-1)
    if len(s) != len(audio["k"].reshape(-1)):
        raise ValueError("s phải có một giá trị mỗi đoạn")

    freq = Counter(thanh_chu(x) for x in s)

    experiment = ThiNghiem(d, m, audio, words, test_mode)
    oof, folds = experiment.chay()
    y = experiment.y

    pooled = so_sanh(
        roc_auc_score(y, oof[0]),
        roc_auc_score(y, oof[1]),
    )

    mean_fold = so_sanh(
        np.mean([f["AUC_moc"] for f in folds]),
        np.mean([f["AUC_du"] for f in folds]),
    )

    print("Đang chạy bootstrap 2.000 lần", flush=True)

    ci = bootstrap(
        y,
        oof,
        m["ho"].to_numpy(),
        m["uid"].to_numpy(),
    )

    within = auc_cung_cong_cu(m, y, oof)

    if test_mode:
        assert len(folds) == 10
        assert ci["so_lan"] == N_BOOT
        assert within["so_cong_cu_du_dieu_kien"] > 0

    result = {
        "che_do_thu": test_mode,
        "phien_ban": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "dem": {
            "so_dong_goc": int(len(d)),
            "so_dong_dung": int(len(m)),
            "so_dong_duong": int(y.sum()),
            "so_dong_am": int(len(y) - y.sum()),
            "so_doan": int(m["_audio"].nunique()),
            "so_filename": int(m["filename"].nunique()),
            "so_cong_cu": int(m["attack_id"].nunique()),
            "so_ho": int(m["ho"].nunique()),
            "so_nguoi": int(m["uid"].nunique()),
        },
        "s_trong_toan_bo_tieng_npz": {
            "so_gia_tri_khac_nhau": len(freq),
            "tan_suat": dict(sorted(freq.items())),
        },
        "luoi_C": CS.tolist(),
        "AUC_gop": pooled,
        "AUC_trung_binh_10_nhom": mean_fold,
        "khoang_95_hieu_AUC_gop": ci,
        "AUC_trong_cung_cong_cu": within,
        "cac_nhom_ngoai": folds,
        "so_canh_bao_hoi_tu": experiment.convergence,
        "thoi_gian_giay": round(time.perf_counter() - start, 3),
    }

    output.mkdir(parents=True, exist_ok=True)
    path = output / "ket_qua.json"

    content = json.dumps(
        result,
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )

    path.write_text(content + "\n", encoding="utf-8")
    print(content)
    print(f"\nĐã ghi {path.resolve()}")


def main():
    parser = argparse.ArgumentParser(
        description="Kiểm tra độc lập bằng nested CV theo họ."
    )
    parser.add_argument("--vao", type=Path, help="Thư mục dữ liệu vào")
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
