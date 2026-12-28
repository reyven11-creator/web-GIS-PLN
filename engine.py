"""Mesin backend WebGIS: Deteksi, Validasi, dan Pemulihan Data Lokasi Pelanggan Listrik.
Versi diperbarui (v2) — mencakup:
- Urutan pemulihan label optimal: Modus Gardu -> kNN Spasial (Haversine) -> Point-in-Polygon (pembanding/pelengkap)
- Validasi kandidat DBSCAN berlapis: Inkonsistensi Poligon (B1) ATAU Batas IQR Intra-Gardu (per gardu >= 8 rekaman, fallback global)
- Kelompok _TANPA_LABEL dipisah per UNITUP / gardu agar tidak mencampur kepadatan 7 kabupaten/kota
- Konfigurasi default DBSCAN eps=300 m, MinPts=3 (atau MinPts=4 sesuai kebutuhan)
- Evaluasi holdout lengkap (group holdout per gardu + buffer eps anti-leakage, multi-seed)
"""
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_fscore_support
from sklearn.neighbors import BallTree, LocalOutlierFactor

SEED, R_M = 42, 6371008.8
WIL = ["kab", "kec", "kel"]
PLC = {"", "0", "0000", "NAN", "NONE", "NULL", "-"}


# ---------- 1. Persiapan & Normalisasi Data ----------
def kosong(s):
    return s.isna() | s.astype(str).str.strip().str.upper().isin(PLC)


def ke_angka(s):
    return pd.to_numeric(s.astype(str).str.strip().str.replace(",", ".", regex=False), errors="coerce")


def pecah(s):
    t = s.astype(str).str.strip()
    kode = t.str.extract(r"^(\d+)\s*-\s*")[0]
    nama = (
        t.str.replace(r"^\d+\s*-\s*", "", regex=True)
        .str.upper()
        .str.replace(r"^(KAB\.|KOTA)\s*", "", regex=True)
        .str.strip()
    )
    return kode, nama


def data_demo(n_gardu=40, per=30, seed=1):
    """Data sintetis berformat sama dengan dataset asli (HANYA untuk uji sistem)."""
    rng = np.random.default_rng(seed)
    rows = []
    area = {
        ("7171", "KOTA MANADO"): (1.47, 124.84),
        ("7102", "KAB. MINAHASA"): (1.25, 124.85),
        ("7172", "KOTA BITUNG"): (1.44, 125.19),
    }
    for (kd, nm), (la, lo) in area.items():
        for g in range(n_gardu):
            gl, gn = la + rng.normal(0, 0.04), lo + rng.normal(0, 0.04)
            for _ in range(per):
                rows.append({
                    "UNITUP": f"311{kd[-1]}0",
                    "NAMAGARDU": f"GD {nm[-3:]} {g:03d}",
                    "LATITUDE": gl + rng.normal(0, 0.002),
                    "LONGITUDE": gn + rng.normal(0, 0.002),
                    "KABUPATEN/KOTA": f"{kd} - {nm}",
                    "KECAMATAN": f"{kd}01 - KEC {g % 4}",
                    "KELURAHAN/DESA": f"{kd}01{g % 4}00{g % 7} - KEL {g % 7}",
                })
    d = pd.DataFrame(rows)
    i = rng.choice(len(d), int(0.03 * len(d)), replace=False)
    k = len(i) // 4
    d.loc[i[:k], ["LATITUDE", "LONGITUDE"]] = np.nan
    d.loc[i[k:2 * k], ["LATITUDE", "LONGITUDE"]] = 0
    for c in ["KABUPATEN/KOTA", "KECAMATAN", "KELURAHAN/DESA"]:
        d.loc[i[2 * k:3 * k], c] = "0"
    d.loc[i[3 * k:], "NAMAGARDU"] = "0000"
    return d


def siapkan(raw):
    df = raw.copy()
    df.columns = [str(c).strip().upper() for c in df.columns]
    for c in ["UNITUP", "NAMAGARDU", "KABUPATEN/KOTA", "KECAMATAN", "KELURAHAN/DESA"]:
        if c not in df:
            df[c] = np.nan
    df["lat"], df["lon"] = ke_angka(df["LATITUDE"]), ke_angka(df["LONGITUDE"])
    for col, nm in zip(["KABUPATEN/KOTA", "KECAMATAN", "KELURAHAN/DESA"], WIL):
        ada = ~kosong(df[col])
        kode, nama = pecah(df[col])
        df[nm + "_kode"] = kode.where(ada)
        df[nm] = nama.where(ada)
    df["gardu"] = df["NAMAGARDU"].astype(str).str.strip().where(~kosong(df["NAMAGARDU"]))
    df["unitup"] = df["UNITUP"].astype(str).str.strip().where(~kosong(df["UNITUP"]))
    return df.reset_index(drop=True)


# ---------- 2. Audit Kualitas Data ----------
def audit(df, lat_rng, lon_rng):
    A = pd.DataFrame(index=df.index)
    A["A1"] = df.lat.isna() | df.lon.isna()
    A["A2"] = ~A.A1 & (((df.lat == 0) & (df.lon == 0)) | ~df.lat.between(*lat_rng) | ~df.lon.between(*lon_rng))
    A["A3"] = df.kab.isna() | df.kec.isna() | df.kel.isna()
    A["A4"] = df.gardu.isna()
    return A, ~(A.A1 | A.A2)


def tabel_wilayah(df, A, tv):
    w = df.assign(kab=df.kab.fillna("TANPA LABEL"), titik=~tv, label=A.A3, gardu_m=A.A4)
    t = w.groupby("kab").agg(
        jumlah=("lat", "size"),
        titik_bermasalah=("titik", "sum"),
        label_bermasalah=("label", "sum"),
        gardu_bermasalah=("gardu_m", "sum"),
    )
    t.loc["TOTAL"] = t.sum()
    return t.reset_index().rename(columns={"kab": "wilayah"})


# ---------- 3. Clustering Spasial & Deteksi Kandidat ----------
def haversine_m(la1, lo1, la2, lo2):
    p1, p2 = np.radians(la1), np.radians(la2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lo2 - lo1) / 2) ** 2
    return 2 * R_M * np.arcsin(np.sqrt(a))


def kelompok(d):
    """Kelompokkan per kabupaten/kota; jika tanpa label kab/kota, pisah berdasarkan UNITUP agar tidak mencampur 7 wilayah."""
    fallback = np.where(d["unitup"].notna(), "UNITUP_" + d["unitup"].astype(str), "TANPA_LABEL")
    return d["kab_kode"].fillna(pd.Series(fallback, index=d.index))


def det_dbscan(d, mask, eps_m, minpts):
    f = pd.Series(False, index=d.index)
    g = kelompok(d)[mask]
    for _, ix in d[mask].groupby(g).groups.items():
        if len(ix) < minpts:
            continue
        lab = DBSCAN(
            eps=eps_m / R_M, min_samples=minpts, metric="haversine", algorithm="ball_tree"
        ).fit_predict(np.radians(d.loc[ix, ["lat", "lon"]].values))
        f.loc[ix] = lab == -1
    return f


def label_dbscan(d, mask, eps_m, minpts):
    """Label klaster per titik: '<kelompok>-<n>' atau 'noise'; kosong bila tidak diproses."""
    lab = pd.Series("", index=d.index)
    g = kelompok(d)[mask]
    for k, ix in d[mask].groupby(g).groups.items():
        if len(ix) < minpts:
            continue
        l = DBSCAN(
            eps=eps_m / R_M, min_samples=minpts, metric="haversine", algorithm="ball_tree"
        ).fit_predict(np.radians(d.loc[ix, ["lat", "lon"]].values))
        lab.loc[ix] = ["noise" if v == -1 else f"{k}-{v}" for v in l]
    return lab


def det_lof(d, mask, cont, k=20):
    f = pd.Series(False, index=d.index)
    g = kelompok(d)[mask]
    for _, ix in d[mask].groupby(g).groups.items():
        if len(ix) <= k + 1:
            continue
        m = LocalOutlierFactor(n_neighbors=k, metric="haversine", algorithm="ball_tree", contamination=cont)
        f.loc[ix] = m.fit_predict(np.radians(d.loc[ix, ["lat", "lon"]].values)) == -1
    return f


def det_iforest(d, mask, cont):
    f = pd.Series(False, index=d.index)
    g = kelompok(d)[mask]
    for _, ix in d[mask].groupby(g).groups.items():
        if len(ix) < 20:
            continue
        f.loc[ix] = IsolationForest(contamination=cont, random_state=SEED).fit_predict(
            d.loc[ix, ["lat", "lon"]].values
        ) == -1
    return f


def suntik(d, tv, frac, jarak, seed=SEED):
    rng = np.random.default_rng(seed)
    cand = d.index[tv & d.gardu.notna()]
    idx = rng.choice(cand, int(len(cand) * frac), replace=False)
    br, dm = rng.uniform(0, 2 * np.pi, len(idx)), rng.uniform(*jarak, len(idx))
    out = d.copy()
    out.loc[idx, "lat"] += np.degrees(dm * np.cos(br) / R_M)
    out.loc[idx, "lon"] += np.degrees(dm * np.sin(br) / (R_M * np.cos(np.radians(d.loc[idx, "lat"]))))
    y = pd.Series(False, index=d.index)
    y[idx] = True
    return out, y


def skor(flag, y, mask):
    p, r, f, _ = precision_recall_fscore_support(y[mask], flag[mask], average="binary", zero_division=0)
    return dict(precision=round(p, 3), recall=round(r, 3), F1=round(f, 3), ditandai=int(flag[mask].sum()))


def grid_dbscan(df, tv, frac=0.05, jarak=(500, 5000), eps_list=(150, 225, 300, 375, 450), mp_list=(3, 4, 6, 8)):
    d_inj, y = suntik(df, tv, frac, jarak)
    g = []
    for e in eps_list:
        for m in mp_list:
            g.append({"eps_m": e, "MinPts": m, **skor(det_dbscan(d_inj, tv, e, m), y, tv)})
    return pd.DataFrame(g).sort_values("F1", ascending=False).reset_index(drop=True)


def perbandingan(df, tv, eps, minpts, frac=0.05):
    h = []
    for nama, jr in {"200-500 m": (200, 500), "500-2.000 m": (500, 2000), "2.000-20.000 m": (2000, 20000)}.items():
        d2, y2 = suntik(df, tv, frac, jr)
        for met, fl in {
            "DBSCAN": det_dbscan(d2, tv, eps, minpts),
            "LOF": det_lof(d2, tv, frac),
            "Isolation Forest": det_iforest(d2, tv, frac),
        }.items():
            h.append({"pergeseran": nama, "metode": met, **skor(fl, y2, tv)})
    return pd.DataFrame(h)


# ---------- 4. Validasi Kandidat & Inkonsistensi Poligon (B1) ----------
def cek_inkonsistensi_poligon(df, tv, gdf, prop):
    """Deteksi B1: titik valid dengan label kab/kota valid tetapi berada di luar poligon kab/kota-nya."""
    b1 = pd.Series(False, index=df.index)
    if gdf is None or prop is None:
        return b1
    mask = tv & df["kab"].notna()
    if mask.sum() == 0:
        return b1
    pl = label_poligon(df, mask, gdf, prop)
    cocok = pl["kab"].notna() & (pl["kab"] != df.loc[mask, "kab"])
    b1.loc[mask] = cocok
    return b1


def validasi(df, tv, kandidat, b1=None, mode_iqr="per_gardu"):
    """Validasi kandidat C1 dengan bukti independen:
    (1) Inkonsistensi poligon B1; ATAU
    (2) Jarak ke median gardu > batas Q3 + 1.5 * IQR (dihitung per gardu jika n >= 8, fallback global).
    """
    jg = pd.Series(np.nan, index=df.index)
    batas_per_baris = pd.Series(np.nan, index=df.index)
    for _, s in df[tv & df.gardu.notna()].groupby("gardu"):
        if len(s) >= 3:
            d_med = haversine_m(s.lat, s.lon, s.lat.median(), s.lon.median())
            jg.loc[s.index] = d_med
            if mode_iqr == "per_gardu" and len(s) >= 8:
                q1_g, q3_g = d_med.quantile(0.25), d_med.quantile(0.75)
                batas_per_baris.loc[s.index] = q3_g + 1.5 * (q3_g - q1_g)

    q1, q3 = jg.quantile(0.25), jg.quantile(0.75)
    batas_global = float(q3 + 1.5 * (q3 - q1)) if jg.notna().any() else 0.0
    batas_efektif = batas_per_baris.fillna(batas_global)

    lolos_jarak = jg > batas_efektif
    if b1 is not None:
        terkonfirmasi = kandidat & (lolos_jarak | b1)
    else:
        terkonfirmasi = kandidat & lolos_jarak
    return terkonfirmasi, batas_global


# ---------- 5. Pemulihan Data (Urutan Optimal: Modus Gardu -> kNN -> Point-in-Polygon) ----------
def label_poligon(d, mask, gdf, prop):
    import geopandas as gpd
    pts = gpd.GeoDataFrame(
        d.loc[mask, []], geometry=gpd.points_from_xy(d.loc[mask, "lon"], d.loc[mask, "lat"]), crs=4326
    )
    j = gpd.sjoin(pts, gdf[list(prop.values()) + ["geometry"]], how="left", predicate="within")
    j = j[~j.index.duplicated()]
    out = pd.DataFrame(index=d.index, columns=WIL, dtype=object)
    for nm, p in zip(WIL, prop.values()):
        out.loc[j.index, nm] = (
            j[p]
            .astype(str)
            .str.upper()
            .str.replace(r"^(KAB\.|KOTA)\s*", "", regex=True)
            .str.strip()
            .where(j[p].notna())
        )
    return out


def knn_label(d, ref_mask, tgt_mask, k=5, d_tgt=None):
    """kNN spasial (Haversine). Referensi dari d[ref_mask]; sasaran dari d_tgt pada tgt_mask."""
    res = pd.DataFrame(index=d.index, columns=WIL, dtype=object)
    T = d if d_tgt is None else d_tgt
    if ref_mask.sum() < k or tgt_mask.sum() == 0:
        return res
    r, t = d[ref_mask], T[tgt_mask]
    _, ind = BallTree(np.radians(r[["lat", "lon"]].values), metric="haversine").query(
        np.radians(t[["lat", "lon"]].values), k=k
    )
    for nm in WIL:
        v = r[nm].to_numpy()
        res.loc[t.index, nm] = [pd.Series(v[i]).mode().iat[0] for i in ind]
    return res


def modus_gardu_label(d, ref_mask, tgt_mask):
    """Pemulihan label wilayah menggunakan modus label pada gardu distribusi (NAMAGARDU) yang sama."""
    res = pd.DataFrame(index=d.index, columns=WIL, dtype=object)
    if tgt_mask.sum() == 0:
        return res
    ref_df = d[ref_mask & d.gardu.notna()]
    if len(ref_df) == 0:
        return res
    for nm in WIL:
        sub = ref_df[ref_df[nm].notna()]
        if len(sub) == 0:
            continue
        modus_map = sub.groupby("gardu")[nm].agg(lambda s: s.mode().iat[0])
        mapped = d.loc[tgt_mask, "gardu"].map(modus_map)
        res.loc[tgt_mask, nm] = mapped
    return res


def _gabung(a, b):
    return " + ".join([x for x in (a, b) if x != "asli"]) or "asli"


def pulihkan(df, A, tv, kandidat, terkonfirmasi, b1=None, gdf=None, prop=None, urutan_label="modus_knn_pip"):
    """Pemulihan data geospasial dibedakan menurut jenis kerusakan:
    1. Estimasi titik pelanggan untuk titik hilang / (0,0) / terkonfirmasi salah berbasis median gardu non-noise.
    2. Pemulihan label wilayah kosong/placeholder (A3):
       - urutan 'modus_knn_pip' (rekomendasi Bab IV.F.4 & V): Modus Gardu -> kNN Spasial -> Point-in-Polygon (jika tersedia)
       - urutan 'pip_knn' (pipeline awal): Point-in-Polygon -> kNN Spasial
    """
    if b1 is None:
        b1 = pd.Series(False, index=df.index)

    out = df.copy()
    out["lat_final"], out["lon_final"] = out.lat.where(tv), out.lon.where(tv)
    out["radius_m"] = np.nan
    out["sumber_titik"] = "asli"
    out["sumber_label"] = "asli"
    for nm in WIL:
        out[nm + "_final"] = out[nm]

    # (1) Estimasi titik pelanggan dari median pelanggan valid non-noise pada gardu yang sama
    ref_titik = tv & ~kandidat & df.gardu.notna()
    stat = {
        g: (
            s.lat.median(),
            s.lon.median(),
            np.percentile(haversine_m(s.lat, s.lon, s.lat.median(), s.lon.median()), 90) if len(s) > 1 else np.nan,
        )
        for g, s in df[ref_titik].groupby("gardu")
    }
    tgt_titik = (~tv | terkonfirmasi) & df.gardu.notna() & df.gardu.isin(stat)
    for i in out.index[tgt_titik]:
        out.loc[i, ["lat_final", "lon_final", "radius_m"]] = stat[df.at[i, "gardu"]]
    out.loc[tgt_titik, "sumber_titik"] = "estimasi median gardu"

    tak_dipercaya = terkonfirmasi & ~tgt_titik
    dd = df.copy()
    dd["lat"], dd["lon"] = out.lat_final, out.lon_final
    perlu = A.A3 & out.lat_final.notna() & ~tak_dipercaya
    ref_label = tv & ~A.A3 & ~kandidat

    def terapkan_modus():
        sisa = perlu & out[[n + "_final" for n in WIL]].isna().any(axis=1)
        if sisa.sum() == 0:
            return
        mg = modus_gardu_label(df, ref_label, sisa)
        for nm in WIL:
            m = sisa & out[nm + "_final"].isna() & mg[nm].notna()
            out.loc[m, nm + "_final"] = mg.loc[m, nm]
        diisi = sisa & mg["kab"].notna() & (out["sumber_label"] == "asli")
        out.loc[diisi, "sumber_label"] = "modus gardu"

    def terapkan_knn():
        sisa = perlu & out[[n + "_final" for n in WIL]].isna().any(axis=1)
        if sisa.sum() == 0:
            return
        kn = knn_label(df, ref_label, sisa, d_tgt=dd)
        for nm in WIL:
            m = sisa & out[nm + "_final"].isna() & kn[nm].notna()
            out.loc[m, nm + "_final"] = kn.loc[m, nm]
        diisi = sisa & kn["kab"].notna() & (out["sumber_label"] == "asli")
        out.loc[diisi, "sumber_label"] = "kNN spasial"

    def terapkan_pip():
        if gdf is None or prop is None:
            return
        sisa = perlu & out[[n + "_final" for n in WIL]].isna().any(axis=1)
        if sisa.sum() == 0:
            return
        pl = label_poligon(dd, sisa, gdf, prop)
        for nm in WIL:
            m = sisa & out[nm + "_final"].isna() & pl[nm].notna()
            out.loc[m, nm + "_final"] = pl.loc[m, nm]
        diisi = sisa & pl["kab"].notna() & (out["sumber_label"] == "asli")
        out.loc[diisi, "sumber_label"] = "point-in-polygon"

    if urutan_label == "pip_knn":
        terapkan_pip()
        terapkan_knn()
    else:
        terapkan_modus()
        terapkan_knn()
        terapkan_pip()

    out["sumber"] = [_gabung(a, b) for a, b in zip(out.sumber_titik, out.sumber_label)]
    out["keyakinan"] = np.where(
        out.sumber.str.contains("kNN"),
        "rendah",
        np.where(out.sumber.str.contains("estimasi"), "sedang", "tinggi"),
    )
    unres = (out.lat_final.isna() | out.kab_final.isna()) & ~tak_dipercaya
    out["status"] = "valid"
    out.loc[terkonfirmasi | b1 | A.A1 | A.A2, "status"] = "kesalahan terkonfirmasi"
    out.loc[out.sumber != "asli", "status"] = "hasil estimasi"
    out.loc[tak_dipercaya, "status"] = "kesalahan terkonfirmasi"
    out.loc[unres, ["status", "sumber", "keyakinan"]] = ["unresolved", "unresolved", "-"]
    out.loc[tak_dipercaya & (out.sumber == "asli"), "keyakinan"] = "-"
    out["kode_kesalahan"] = [
        ",".join(
            [c for c in A.columns if A.at[i, c]]
            + (["B1"] if b1.at[i] else [])
            + (["C1"] if terkonfirmasi.at[i] else [])
        )
        for i in A.index
    ]
    return out


# ---------- 6. Evaluasi Holdout (Group Holdout per Gardu + Buffer Anti-Leakage) ----------
def evaluasi_holdout(df, A, tv, kandidat, eps_m=300):
    rng = np.random.default_rng(SEED)
    d = df[tv & ~kandidat & ~A.A3 & df.gardu.notna()]
    if d.gardu.nunique() < 5:
        return {"catatan": "Data berlabel lengkap terlalu sedikit untuk evaluasi."}

    uji_g = set(rng.choice(d.gardu.unique(), size=max(1, int(d.gardu.nunique() * 0.2)), replace=False))
    uji = d.gardu.isin(uji_g)
    latih = ~uji

    # Buffer spasial eps_m untuk mencegah kebocoran spasial tetangga berjarak < eps_m dari titik uji
    if latih.sum() > 0 and uji.sum() > 0:
        tree_uji = BallTree(np.radians(d.loc[uji, ["lat", "lon"]].values), metric="haversine")
        dist_rad, _ = tree_uji.query(np.radians(d.loc[latih, ["lat", "lon"]].values), k=1)
        aman_buffer = (dist_rad[:, 0] * R_M) >= eps_m
        latih_idx = d.index[latih][aman_buffer]
        latih_mask = d.index.isin(latih_idx)
    else:
        latih_mask = latih

    pred = knn_label(d, latih_mask, uji)
    hasil = {
        f"match rate kNN (buffer {int(eps_m)}m) - {nm} (%)": round(
            float((pred.loc[uji, nm] == d.loc[uji, nm]).mean() * 100), 2
        )
        for nm in WIL
    }

    # Evaluasi estimasi titik (5 pengulangan acak per gardu >= 3 rekaman)
    err = []
    for _, s in d.groupby("gardu"):
        if len(s) < 3:
            continue
        pilih_idx = rng.choice(s.index, size=min(3, len(s)), replace=False)
        for i in pilih_idx:
            r = s.drop(i)
            err.append(haversine_m(s.at[i, "lat"], s.at[i, "lon"], r.lat.median(), r.lon.median()))
    if err:
        hasil.update({
            "error estimasi titik - median (m)": round(float(np.median(err)), 1),
            "error estimasi titik - rerata (m)": round(float(np.mean(err)), 1),
            "error estimasi titik - P90 (m)": round(float(np.percentile(err, 90)), 1),
            "gardu diuji (estimasi titik)": int((d.groupby("gardu").size() >= 3).sum()),
        })
    hasil["rekaman diuji (label)"] = int(uji.sum())
    hasil["rekaman latih setelah buffer"] = int(latih_mask.sum())
    return hasil


# ---------- 7. Orkestrasi Pipeline ----------
def jalankan(
    raw,
    lat_rng=(0.2, 2.2),
    lon_rng=(123.5, 125.6),
    eps_m=300,
    minpts=3,
    gdf=None,
    prop=None,
    cari_param=False,
    mode_iqr="per_gardu",
    urutan_label="modus_knn_pip",
):
    df = siapkan(raw)
    A, tv = audit(df, lat_rng, lon_rng)
    grid = None
    if cari_param:
        grid = grid_dbscan(df, tv)
        eps_m, minpts = int(grid.loc[0, "eps_m"]), int(grid.loc[0, "MinPts"])

    lab = label_dbscan(df, tv, eps_m, minpts)
    kandidat = lab == "noise"
    b1 = cek_inkonsistensi_poligon(df, tv, gdf, prop)
    terkonfirmasi, batas = validasi(df, tv, kandidat, b1=b1, mode_iqr=mode_iqr)
    out = pulihkan(df, A, tv, kandidat, terkonfirmasi, b1=b1, gdf=gdf, prop=prop, urutan_label=urutan_label)

    ring = {
        "Total rekaman": len(df),
        "A1 titik lokasi kosong": int(A.A1.sum()),
        "A2 titik (0,0)/di luar rentang": int(A.A2.sum()),
        "A3 label wilayah kosong/placeholder": int(A.A3.sum()),
        "A4 gardu kosong/placeholder": int(A.A4.sum()),
        "B1 inkonsistensi poligon": int(b1.sum()),
        "Parameter DBSCAN": f"eps={eps_m} m, MinPts={minpts}",
        "Kandidat kesalahan (DBSCAN C1)": int(kandidat.sum()),
        "Batas IQR global (m)": round(batas, 1),
        "Mode validasi IQR": mode_iqr,
        "Kesalahan terkonfirmasi (C1)": int(terkonfirmasi.sum()),
        "Label via modus gardu": int((out.sumber_label == "modus gardu").sum()),
        "Label via kNN spasial": int((out.sumber_label == "kNN spasial").sum()),
        "Label via point-in-polygon": int((out.sumber_label == "point-in-polygon").sum()),
        "Titik diestimasi (titik hilang/(0,0))": int(((out.sumber_titik != "asli") & ~tv).sum()),
        "Titik pengganti (kesalahan terkonfirmasi)": int(((out.sumber_titik != "asli") & tv).sum()),
        "Unresolved": int((out.status == "unresolved").sum()),
    }
    out["klaster"], out["kandidat_c1"], out["c1_terkonfirmasi"] = lab, kandidat, terkonfirmasi
    return dict(
        out=out,
        ringkas=ring,
        wilayah=tabel_wilayah(df, A, tv),
        grid=grid,
        eps_m=eps_m,
        minpts=minpts,
        ctx=dict(df=df, A=A, tv=tv, kandidat=kandidat),
    )
