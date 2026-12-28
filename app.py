"""WebGIS Deteksi dan Perbaikan Data Lokasi Pelanggan Listrik (Flask + Leaflet).
Mesin: engine.py (v2).
Env: ADMIN_USERNAME, ADMIN_PASSWORD, SECRET_KEY, DATA_DIR.
"""
import io
import json
import os
import pickle
import tempfile
import uuid
import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, request, send_file, session
import engine as E

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 60 * 1024 * 1024
app.secret_key = os.environ.get("SECRET_KEY", "ganti-di-produksi-lokal")
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("RENDER", "") == "true",
)
DATA_DIR = os.environ.get("DATA_DIR", os.path.join(tempfile.gettempdir(), "webgis_skripsi_v2"))
os.makedirs(DATA_DIR, exist_ok=True)

KOLOM = [
    "gardu", "lat", "lon", "kab", "kec", "kel",
    "lat_final", "lon_final", "radius_m", "kab_final", "kec_final", "kel_final",
    "sumber", "keyakinan", "status", "kode_kesalahan", "klaster", "kandidat_c1", "c1_terkonfirmasi",
]
EKSPOR = {
    "lat_final": "LAT_FINAL", "lon_final": "LON_FINAL", "radius_m": "RADIUS_M",
    "kab_final": "KAB_FINAL", "kec_final": "KEC_FINAL", "kel_final": "KEL_FINAL",
    "sumber": "SUMBER_METODE", "keyakinan": "KEYAKINAN", "status": "STATUS",
    "kode_kesalahan": "KODE", "kandidat_c1": "KANDIDAT_C1", "c1_terkonfirmasi": "C1_TERKONFIRMASI",
}


# ---------- Autentikasi peran ----------
PUBLIC_GETS = {"index", "state", "titik", "unduh", "health"}


def _is_admin():
    return session.get("role") == "admin"


@app.before_request
def _auth():
    admin_password = os.environ.get("ADMIN_PASSWORD")

    # Login dan logout selalu dapat diakses.
    if request.endpoint in {"login", "logout", "auth_status"}:
        return None

    if request.endpoint == "unduh" and request.view_args.get("fmt") == "verifikasi":
        if not _is_admin():
            return jsonify(error="Akses khusus administrator."), 403

    # Viewer publik: halaman, peta, hasil, dan unduh CSV/Excel dapat dibuka tanpa login.
    if request.endpoint in PUBLIC_GETS:
        return None

    # Semua endpoint pengelolaan wajib login admin.
    if admin_password and not _is_admin():
        return jsonify(error="Akses khusus administrator."), 403

    # Jika belum dikonfigurasi, endpoint lama tetap dapat digunakan secara lokal.
    if not admin_password:
        return None


@app.post("/api/login")
def login():
    data = request.get_json(silent=True) or request.form
    username = str(data.get("username", "")).strip()
    password = str(data.get("password", ""))
    expected_user = os.environ.get("ADMIN_USERNAME", "admin")
    expected_password = os.environ.get("ADMIN_PASSWORD")

    if not expected_password:
        return jsonify(error="ADMIN_PASSWORD belum dikonfigurasi di server."), 503
    if username != expected_user or password != expected_password:
        return jsonify(error="Username atau password salah."), 401

    session.clear()
    session["role"] = "admin"
    session["username"] = username
    return jsonify(role="admin", username=username)


@app.post("/api/logout")
def logout():
    session.clear()
    return jsonify(role="viewer")


@app.get("/api/auth")
def auth_status():
    return jsonify(role="admin" if _is_admin() else "viewer", username=session.get("username") if _is_admin() else None)


def _sid():
    session.setdefault("sid", uuid.uuid4().hex)
    return session["sid"]


def _p(ext="pkl"):
    return os.path.join(DATA_DIR, f"{_sid()}.{ext}")


def _load():
    p = _p()
    if not os.path.exists(p):
        return None
    with open(p, "rb") as f:
        return pickle.load(f)


def _verif():
    p = _p("json")
    return json.load(open(p, encoding="utf8")) if os.path.exists(p) else {}


def _tabel(df):
    return json.loads(df.to_json(orient="records", force_ascii=False))


def _export(out):
    o = out.rename(columns=EKSPOR).copy()
    o["KESALAHAN_PASTI"] = o["KODE"].str.contains("A", na=False)
    return o


@app.get("/")
def index():
    return send_file(os.path.join(app.root_path, "index.html"), mimetype="text/html")


@app.post("/api/pratinjau")
def pratinjau():
    f = request.files.get("data")
    if not f:
        return jsonify(error="Pilih berkas."), 400
    try:
        raw = pd.read_csv(f) if f.filename.lower().endswith(".csv") else pd.read_excel(f)
    except Exception as e:
        return jsonify(error=f"File tidak bisa dibaca: {e}"), 400
    kol = [str(c).strip().upper() for c in raw.columns]
    wajib = ["LATITUDE", "LONGITUDE"]
    saran = ["UNITUP", "NAMAGARDU", "KABUPATEN/KOTA", "KECAMATAN", "KELURAHAN/DESA"]
    return jsonify(
        baris=len(raw),
        kolom=kol,
        hilang_wajib=[c for c in wajib if c not in kol],
        hilang_saran=[c for c in saran if c not in kol],
    )


@app.post("/api/proses")
def proses():
    f, g = request.files.get("data"), request.form.get
    if g("demo") == "1":
        raw = E.data_demo()
    elif f:
        try:
            raw = pd.read_csv(f) if f.filename.lower().endswith(".csv") else pd.read_excel(f)
        except Exception as e:
            return jsonify(error=f"File tidak bisa dibaca: {e}"), 400
    else:
        return jsonify(error="Pilih file dataset atau gunakan data demo."), 400

    if not {"LATITUDE", "LONGITUDE"} <= {str(c).strip().upper() for c in raw.columns}:
        return jsonify(error="Kolom wajib LATITUDE dan LONGITUDE tidak ditemukan."), 400

    gdf = prop = poly = None
    fp = request.files.get("poligon")
    if fp and fp.filename:
        import geopandas as gpd
        gdf = gpd.read_file(io.BytesIO(fp.read())).to_crs(4326)
        prop = {
            "kab": g("prop_kab", "KABKOT"),
            "kec": g("prop_kec", "KECAMATAN"),
            "kel": g("prop_kel", "DESA"),
        }
        hilang = [v for v in prop.values() if v not in gdf.columns]
        if hilang:
            return jsonify(
                error=f"Atribut {hilang} tidak ada di GeoJSON. Atribut tersedia: {[c for c in gdf.columns if c != 'geometry']}"
            ), 400
        poly = json.loads(gdf[list(prop.values()) + ["geometry"]].to_json())

    try:
        r = E.jalankan(
            raw,
            (float(g("lat_min", 0.2)), float(g("lat_max", 2.2))),
            (float(g("lon_min", 123.5)), float(g("lon_max", 125.6))),
            float(g("eps", 300)),
            int(g("minpts", 3)),
            gdf,
            prop,
            g("cari_param") == "1",
            mode_iqr=g("mode_iqr", "per_gardu"),
            urutan_label=g("urutan_label", "modus_knn_pip"),
        )
    except Exception as e:
        return jsonify(error=f"Pemrosesan gagal: {e}"), 500

    o = r["out"]
    # Peta kabupaten -> daftar kecamatan untuk filter berjenjang
    kec_per_kab = {}
    for kab_val, grp in o.dropna(subset=["kab_final", "kec_final"]).groupby("kab_final"):
        kec_per_kab[kab_val] = sorted(grp["kec_final"].unique().tolist())

    payload = dict(
        ringkas=r["ringkas"],
        status=o.status.value_counts().to_dict(),
        wilayah=_tabel(r["wilayah"]),
        grid=_tabel(r["grid"].head(10)) if r["grid"] is not None else None,
        kabupaten=sorted(o.kab_final.dropna().unique().tolist()),
        kecamatan=sorted(o.kec_final.dropna().unique().tolist()),
        kec_per_kab=kec_per_kab,
        demo=g("demo") == "1",
        per_kab=_tabel(
            o.assign(kab_final=o.kab_final.fillna("TANPA LABEL"))
            .groupby(["kab_final", "status"])
            .size()
            .unstack(fill_value=0)
            .reset_index()
        ),
    )
    with open(_p(), "wb") as fh:
        pickle.dump(
            {
                "out": o[KOLOM],
                "ringkas": r["ringkas"],
                "wilayah": r["wilayah"],
                "grid": r["grid"],
                "poly": poly,
                "ctx": r["ctx"],
                "eps": r["eps_m"],
                "minpts": r["minpts"],
                "payload": payload,
            },
            fh,
        )
    if os.path.exists(_p("json")):
        os.remove(_p("json"))
    return jsonify(payload)


@app.get("/api/state")
def state():
    s = _load()
    return jsonify(s["payload"] if s else {})


@app.get("/api/titik")
def titik():
    s = _load()
    if not s:
        return jsonify(titik=[], gardu=[], poligon=None)
    h = s["out"]
    h = h[h.lat_final.notna()]
    a = request.args
    if a.getlist("status"):
        h = h[h.status.isin(a.getlist("status"))]
    if a.get("kab"):
        h = h[h.kab_final == a["kab"]]
    if a.get("kec"):
        h = h[h.kec_final == a["kec"]]
    q = a.get("gardu", "").strip()
    if q:
        h = h[h.gardu.astype(str).str.contains(q, case=False, na=False, regex=False)]

    # Agregasi centroid gardu untuk lapisan gardu (fitur baru WebGIS v2)
    gardu_list = []
    valid_g = h[h.gardu.notna()]
    if len(valid_g) > 0:
        g_agg = (
            valid_g.groupby("gardu")
            .agg(
                lat=("lat_final", "median"),
                lon=("lon_final", "median"),
                jumlah=("lat_final", "size"),
                kab=("kab_final", "first"),
                kec=("kec_final", "first"),
            )
            .reset_index()
        )
        g_agg["lat"] = g_agg["lat"].round(6)
        g_agg["lon"] = g_agg["lon"].round(6)
        gardu_list = g_agg.astype(object).where(g_agg.notna(), None).to_dict("records")

    o = pd.DataFrame({
        "id": h.index,
        "lat": h.lat_final.round(6),
        "lon": h.lon_final.round(6),
        "status": h.status,
        "gardu": h.gardu,
        "sumber": h.sumber,
        "kode": h.kode_kesalahan,
        "yakin": h.keyakinan,
        "rad": h.radius_m.round(0),
        "la": h.lat.round(6),
        "lo": h.lon.round(6),
        "kab": h.kab_final,
        "kec": h.kec_final,
        "kel": h.kel_final,
        "kl": h.klaster,
        "kd": h.kandidat_c1,
        "tk": h.c1_terkonfirmasi,
    })
    o = o.astype(object).where(o.notna(), None)
    return Response(
        json.dumps({"titik": o.to_dict("records"), "gardu": gardu_list, "poligon": s["poly"]}, default=str),
        mimetype="application/json",
    )


@app.post("/api/evaluasi")
def evaluasi():
    s = _load()
    if not s:
        return jsonify(error="Belum ada hasil."), 400
    c = s["ctx"]
    return jsonify(E.evaluasi_holdout(c["df"], c["A"], c["tv"], c["kandidat"], eps_m=s["eps"]))


@app.post("/api/perbandingan")
def perbandingan():
    s = _load()
    if not s:
        return jsonify(error="Belum ada hasil."), 400
    c = s["ctx"]
    return jsonify(_tabel(E.perbandingan(c["df"], c["tv"], s["eps"], s["minpts"])))


@app.get("/api/sampel")
def sampel():
    s = _load()
    if not s:
        return jsonify(error="Belum ada hasil."), 400
    o = s["out"]
    n = int(request.args.get("n", 30))
    out = []
    for nama, m in (
        ("terkonfirmasi", o.kandidat_c1 & o.c1_terkonfirmasi),
        ("tidak terkonfirmasi", o.kandidat_c1 & ~o.c1_terkonfirmasi),
    ):
        for i, r in o[m].sample(min(n, int(m.sum())), random_state=42).iterrows():
            out.append(dict(id=int(i), kelompok=nama, gardu=r.gardu, lat=r.lat, lon=r.lon, kab=r.kab, kec=r.kec))
    return jsonify(sampel=out, verif=_verif())


@app.post("/api/verifikasi")
def verifikasi():
    b = request.get_json(force=True)
    v = _verif()
    v[str(b["id"])] = dict(nilai=b["nilai"], catatan=b.get("catatan", ""), kelompok=b.get("kelompok", ""))
    json.dump(v, open(_p("json"), "w", encoding="utf8"), ensure_ascii=False)

    def ring(k):
        x = [r for r in v.values() if r["kelompok"] == k and r["nilai"] in ("wajar", "tidak wajar")]
        t = sum(r["nilai"] == "tidak wajar" for r in x)
        return dict(dinilai=len(x), tidak_wajar=t, persen=round(t / len(x) * 100, 1) if x else None)

    return jsonify(dinilai=len(v), terkonfirmasi=ring("terkonfirmasi"), tidak_terkonfirmasi=ring("tidak terkonfirmasi"))


@app.get("/unduh/<fmt>")
def unduh(fmt):
    s = _load()
    if not s:
        return "Belum ada hasil.", 404
    if fmt == "verifikasi":
        v = pd.DataFrame([dict(id=k, **x) for k, x in _verif().items()])
        return Response(
            v.to_csv(index=False).encode("utf-8-sig"),
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=verifikasi.csv"},
        )
    o = _export(s["out"])
    if fmt == "csv":
        return Response(
            o.to_csv(index=False).encode("utf-8-sig"),
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=hasil_pemulihan.csv"},
        )
    bio = io.BytesIO()
    with pd.ExcelWriter(bio) as xw:
        o.to_excel(xw, sheet_name="hasil", index=False)
        s["wilayah"].to_excel(xw, sheet_name="tabel_wilayah", index=False)
        pd.Series(s["ringkas"]).to_frame("nilai").to_excel(xw, sheet_name="ringkasan")
        if s["grid"] is not None:
            s["grid"].to_excel(xw, sheet_name="grid_dbscan", index=False)
    bio.seek(0)
    return send_file(bio, as_attachment=True, download_name="hasil_pemulihan.xlsx")


@app.get("/health")
def health():
    return "ok"


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
