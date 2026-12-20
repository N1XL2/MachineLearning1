import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import accuracy_score, classification_report

import core

st.set_page_config(
    page_title="Sentimen Ulasan Layanan Publik",
    layout="wide",
    initial_sidebar_state="expanded",
)

WARNA = {"negatif": "#B5523B", "netral": "#8C929A", "positif": "#3E7C59", "others": "#B28B3C"}
AKSEN = "#1F5F5B"
GARIS = "#E1DED5"

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&display=swap');
html, body, .stApp, .stMarkdown, label, input, textarea, button, p, li {
    font-family: 'IBM Plex Sans', sans-serif;
}
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1180px; }
h1 { font-size: 1.6rem !important; font-weight: 600 !important; letter-spacing: -0.015em; margin-bottom: 0.25rem !important; }
h2, h3 { font-weight: 600 !important; letter-spacing: -0.01em; }
[data-testid="stSidebar"] { border-right: 1px solid #E1DED5; }
[data-testid="stSidebar"] .block-container { padding-top: 1.8rem; }

/* Kartu KPI */
.kpi {
    border: 1px solid #E1DED5;
    border-radius: 8px;
    padding: 15px 18px;
    background: #FBFAF7;
    box-shadow: 0 1px 2px rgba(34, 39, 43, 0.04);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
    height: 100%;
}
.kpi:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 10px rgba(34, 39, 43, 0.06);
}
.kpi .l { font-size: .73rem; font-weight: 500; color: #6B7280; text-transform: uppercase; letter-spacing: .06em; }
.kpi .v { font-size: 1.55rem; font-weight: 600; color: #22272B; margin-top: 4px; line-height: 1.25; }
.kpi .s { font-size: .8rem; color: #6B7280; margin-top: 4px; }

/* Kartu Hasil Prediksi */
.hasil {
    border: 1px solid #E1DED5;
    border-left: 5px solid var(--c);
    border-radius: 8px;
    background: #FBFAF7;
    padding: 16px 20px;
    margin: 8px 0 16px 0;
    box-shadow: 0 1px 3px rgba(34, 39, 43, 0.04);
}
.hasil .l { font-size: .74rem; font-weight: 500; color: #6B7280; text-transform: uppercase; letter-spacing: .06em; }
.hasil .v { font-size: 1.55rem; font-weight: 600; color: var(--c); margin-top: 2px; }
.hasil .s { font-size: .85rem; color: #4B5563; margin-top: 3px; }

/* Kotak Info Catatan */
.catatan {
    font-size: .85rem;
    color: #4B5563;
    line-height: 1.6;
    background: #F2F0E9;
    border-left: 3px solid #C8C3B4;
    padding: 10px 14px;
    border-radius: 0 6px 6px 0;
    margin-top: 8px;
}

/* Container border lebih halus */
[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: #E1DED5 !important;
    border-radius: 8px !important;
    background-color: #FBFAF7;
}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- helper
def kpi(label, nilai, sub=""):
    st.markdown(
        f'<div class="kpi"><div class="l">{label}</div><div class="v">{nilai}</div>'
        f'<div class="s">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def tata_letak(fig, tinggi=300):
    fig.update_layout(
        height=tinggi,
        margin=dict(l=4, r=16, t=12, b=4),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Sans, sans-serif", size=12, color="#22272B"),
        legend=dict(orientation="h", y=1.14, x=0, title_text=""),
        hoverlabel=dict(bgcolor="#FBFAF7", bordercolor=GARIS, font_color="#22272B"),
    )
    fig.update_xaxes(gridcolor=GARIS, zeroline=False)
    fig.update_yaxes(gridcolor=GARIS, zeroline=False)
    return fig


def bar_probabilitas(probs):
    fig = go.Figure(
        go.Bar(
            x=[p * 100 for p in probs],
            y=[l.capitalize() for l in core.LABELS],
            orientation="h",
            marker=dict(color=[WARNA[l] for l in core.LABELS], cornerradius=4),
            text=[f"{p * 100:.1f}%" for p in probs],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}: <b>%{x:.2f}%</b><extra></extra>",
        )
    )
    fig = tata_letak(fig, 215)
    fig.update_xaxes(range=[0, 114], ticksuffix="%")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


@st.cache_data
def muat_hasil():
    return pd.read_csv(core.BASE / "data" / "hasil_eksperimen.csv")


KELAS_ENC = ["negatif", "netral", "others", "positif"]


@st.cache_data
def muat_prediksi():
    f = core.BASE / "data" / "prediksi.npz"
    if not f.exists():
        return {}
    z = np.load(f)
    return {k: z[k] for k in z.files}


@st.cache_data
def muat_ytest():
    f = core.BASE / "data" / "y_test.csv"
    if not f.exists():
        return None
    y = pd.read_csv(f).iloc[:, -1].astype(str).str.lower().str.strip()
    return y.map({k: i for i, k in enumerate(KELAS_ENC)}).to_numpy()


@st.cache_resource(show_spinner=False)
def ambil_model(nama):
    return core.load(nama)


# ---------------------------------------------------------------- sidebar
st.sidebar.markdown("### Sentimen Ulasan")
st.sidebar.caption("Klasifikasi ulasan aplikasi layanan publik ke 4 kelas")
st.sidebar.markdown("---")

halaman = st.sidebar.radio(
    "Navigasi",
    ["Overview", "Eksperimen", "Prediksi Tunggal", "Prediksi Batch"],
    label_visibility="collapsed",
)

model_nama = None
if halaman not in ("Overview", "Eksperimen"):
    st.sidebar.markdown("---")
    pilihan = core.tersedia()
    if pilihan:
        model_nama = st.sidebar.selectbox("Pilih Model", pilihan)
        st.sidebar.markdown(
            f'<div class="catatan" style="margin-top:4px; font-size:0.8rem;">'
            f'{core.SPEC[model_nama]["ket"]}</div>',
            unsafe_allow_html=True,
        )


def butuh_model():
    if model_nama is None:
        st.warning(
            "Belum ada model di folder `models/`. Jalankan sel di `export_artifacts.py` "
            "pada notebook, lalu salin hasilnya ke folder tersebut."
        )
        st.stop()


# ---------------------------------------------------------------- overview
if halaman == "Overview":
    st.title("Overview Eksperimen")
    st.caption(
        "Perbandingan tiga pendekatan pada data uji 13.253 ulasan "
        "(pembagian stratified 80/20)."
    )

    hasil = muat_hasil()
    terbaik = hasil.loc[hasil["F1 Macro"].idxmax()]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kpi("Jumlah ulasan", "66.262", "setelah dataset diseimbangkan")
    with k2:
        kpi("Model terbaik", terbaik["Metode"], f"skenario {terbaik['Skenario']}")
    with k3:
        kpi("F1 macro", f"{terbaik['F1 Macro']:.3f}", "data uji")
    with k4:
        kpi("Akurasi", f"{terbaik['Accuracy']:.3f}", "data uji")

    st.write("")
    kiri, kanan = st.columns([1, 1.25], gap="medium")

    with kiri:
        with st.container(border=True):
            st.subheader("Distribusi kelas")
            dist = {"positif": 26988, "negatif": 20849, "netral": 17526, "others": 899}
            fig = go.Figure(
                go.Bar(
                    x=list(dist.values()),
                    y=[k.capitalize() for k in dist],
                    orientation="h",
                    marker=dict(color=[WARNA[k] for k in dist], cornerradius=4),
                    text=[f"{v:,}".replace(",", ".") for v in dist.values()],
                    textposition="outside",
                    cliponaxis=False,
                    hovertemplate="%{y}: <b>%{x:,} ulasan</b><extra></extra>",
                )
            )
            fig = tata_letak(fig, 250)
            fig.update_yaxes(autorange="reversed", showgrid=False)
            fig.update_xaxes(range=[0, 33500])
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            st.markdown(
                '<div class="catatan">Label dibuat dari rating (1–2 negatif, 3 netral, 4–5 positif) '
                "dan kelas <i>others</i> dari pola kata. Kelas <i>others</i> hanya 1,4% data, "
                "jadi metrik per kelasnya lebih mudah berubah.</div>",
                unsafe_allow_html=True,
            )

    with kanan:
        with st.container(border=True):
            st.subheader("Model terbaik tiap pendekatan")
            per = hasil.loc[hasil.groupby("Pendekatan")["F1 Macro"].idxmax()].sort_values("F1 Macro")
            fig = go.Figure()
            fig.add_bar(
                name="Akurasi",
                y=per["Pendekatan"],
                x=per["Accuracy"],
                orientation="h",
                marker=dict(color="#A9B8B3", cornerradius=4),
                text=per["Accuracy"].round(3),
                textposition="outside",
                hovertemplate="%{y} (Akurasi): <b>%{x:.4f}</b><extra></extra>",
            )
            fig.add_bar(
                name="F1 macro",
                y=per["Pendekatan"],
                x=per["F1 Macro"],
                orientation="h",
                marker=dict(color=AKSEN, cornerradius=4),
                text=per["F1 Macro"].round(3),
                textposition="outside",
                hovertemplate="%{y} (F1 Macro): <b>%{x:.4f}</b><extra></extra>",
            )
            fig = tata_letak(fig, 315)
            fig.update_xaxes(range=[0, 1.1])
            fig.update_yaxes(showgrid=False)
            fig.update_layout(barmode="group")
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    st.write("")
    st.subheader("Seluruh eksperimen")
    f1, _ = st.columns([2, 3])
    with f1:
        sel = st.multiselect(
            "Filter Pendekatan",
            sorted(hasil["Pendekatan"].unique()),
            default=sorted(hasil["Pendekatan"].unique()),
        )
    tampil = hasil[hasil["Pendekatan"].isin(sel)].sort_values("F1 Macro", ascending=False)
    tampil = tampil[
        [
            "Pendekatan",
            "Metode",
            "Skenario",
            "Accuracy",
            "Precision Macro",
            "Recall Macro",
            "F1 Macro",
            "F1 Weighted",
        ]
    ]
    fmt = {
        c: st.column_config.NumberColumn(format="%.4f")
        for c in ["Accuracy", "Precision Macro", "Recall Macro", "F1 Macro", "F1 Weighted"]
    }
    st.dataframe(tampil, hide_index=True, use_container_width=True, column_config=fmt)


# ---------------------------------------------------------------- eksperimen
elif halaman == "Eksperimen":
    st.title("Detail Eksperimen")
    st.caption("Pilih satu eksperimen untuk melihat kinerjanya per kelas.")
    hasil = muat_hasil().reset_index(drop=True)
    nama = hasil["Pendekatan"] + "  |  " + hasil["Metode"] + "  |  " + hasil["Skenario"]
    pilih = st.selectbox("Eksperimen", nama.tolist())
    r = hasil.loc[nama == pilih].iloc[0]

    k1, k2, k3 = st.columns(3)
    with k1:
        kpi("Akurasi", f"{r['Accuracy']:.4f}")
    with k2:
        kpi("F1 macro", f"{r['F1 Macro']:.4f}")
    with k3:
        kpi("F1 weighted", "-" if pd.isna(r["F1 Weighted"]) else f"{r['F1 Weighted']:.4f}")
    st.write("")

    if r["Pendekatan"] == "ML Klasik":
        with st.container(border=True):
            st.subheader("F1 per kelas")
            f1 = [r["F1 Negatif"], r["F1 Netral"], r["F1 Positif"], r["F1 Others"]]
            nm = ["negatif", "netral", "positif", "others"]
            fig = go.Figure(
                go.Bar(
                    x=[n.capitalize() for n in nm],
                    y=f1,
                    marker=dict(color=[WARNA[n] for n in nm], cornerradius=4),
                    text=[f"{v:.3f}" for v in f1],
                    textposition="outside",
                    cliponaxis=False,
                    hovertemplate="Kelas %{x}: <b>%{y:.4f}</b><extra></extra>",
                )
            )
            fig = tata_letak(fig, 280)
            fig.update_yaxes(range=[0, 1.08])
            fig.update_xaxes(showgrid=False)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            st.markdown(
                '<div class="catatan">Kelas netral paling sulit dikenali: ulasan bintang 3 '
                "sering berisi campuran keluhan dan pujian.</div>",
                unsafe_allow_html=True,
            )
    else:
        pred = muat_prediksi().get(r["Kunci"])
        y = muat_ytest()
        if pred is None:
            st.info("Data prediksi untuk eksperimen ini belum ada.")
        elif y is None:
            st.info(
                "Confusion matrix butuh label data uji. Simpan dari notebook sebagai "
                "`data/y_test.csv` (lihat README), lalu muat ulang halaman ini."
            )
        elif len(y) != len(pred):
            st.error(f"Jumlah baris y_test.csv ({len(y)}) tidak sama dengan data uji ({len(pred)}).")
        else:
            acc = float((y == pred).mean())
            if abs(acc - r["Accuracy"]) > 0.002:
                st.warning(
                    f"Akurasi yang dihitung ulang ({acc:.4f}) berbeda dari tabel hasil "
                    f"({r['Accuracy']:.4f}). Pastikan y_test.csv berasal dari pembagian "
                    "data uji yang sama."
                )
            cm = np.zeros((4, 4), dtype=int)
            for t, p in zip(y, pred):
                cm[t, p] += 1
            nm = [k.capitalize() for k in KELAS_ENC]
            kiri, kanan = st.columns([1, 1], gap="medium")
            with kiri:
                with st.container(border=True):
                    st.subheader("Confusion matrix")
                    fig = go.Figure(
                        go.Heatmap(
                            z=cm,
                            x=nm,
                            y=nm,
                            colorscale=[[0, "#F7F6F2"], [1, AKSEN]],
                            text=cm,
                            texttemplate="%{text}",
                            showscale=False,
                            hovertemplate="Sebenarnya: %{y}<br>Prediksi: %{x}<br>Jumlah: <b>%{z}</b><extra></extra>",
                        )
                    )
                    fig = tata_letak(fig, 330)
                    fig.update_xaxes(title="Prediksi", showgrid=False)
                    fig.update_yaxes(title="Sebenarnya", autorange="reversed", showgrid=False)
                    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            with kanan:
                with st.container(border=True):
                    st.subheader("Per kelas")
                    rep = classification_report(
                        y, pred, labels=[0, 1, 2, 3], target_names=nm, output_dict=True, zero_division=0
                    )
                    tab = pd.DataFrame(rep).T.loc[
                        nm + ["macro avg"], ["precision", "recall", "f1-score", "support"]
                    ]
                    tab.columns = ["Precision", "Recall", "F1", "Data uji"]
                    st.dataframe(tab.round(3), use_container_width=True)

    st.write("")
    st.subheader("Baseline dibanding EDA")
    bd = hasil.pivot_table(
        index=["Pendekatan", "Metode"], columns="Skenario", values="F1 Macro"
    ).reset_index()
    bd["Selisih (EDA - Baseline)"] = bd["EDA"] - bd["Baseline"]
    st.dataframe(
        bd.sort_values("Selisih (EDA - Baseline)", ascending=False),
        hide_index=True,
        use_container_width=True,
        column_config={
            c: st.column_config.NumberColumn(format="%.4f")
            for c in ["Baseline", "EDA", "Selisih (EDA - Baseline)"]
        },
    )


# ---------------------------------------------------------------- prediksi tunggal
elif halaman == "Prediksi Tunggal":
    st.title("Prediksi Tunggal")
    st.caption("Masukkan satu ulasan, model akan menentukan kelas sentimennya.")
    butuh_model()

    contoh = {
        "Tulis sendiri": "",
        "Contoh positif": "aplikasinya mudah dipakai, klaim jht cepat cair",
        "Contoh negatif": "aplikasi error terus, kecewa sekali",
        "Contoh netral": "kadang bisa kadang tidak bisa dibuka",
        "Contoh others": "kode otp tidak pernah masuk",
    }

    def isi_contoh():
        st.session_state["teks"] = contoh[st.session_state["contoh"]]

    with st.container(border=True):
        c_kiri, c_kanan = st.columns([1.2, 1], gap="medium")
        with c_kiri:
            st.selectbox("Isi dengan contoh", list(contoh), key="contoh", on_change=isi_contoh)
        with c_kanan:
            st.write("")
            st.write("")
            bandingkan = st.checkbox("Bandingkan dengan semua model yang tersedia")

        teks = st.text_area(
            "Teks ulasan",
            key="teks",
            height=120,
            placeholder="Contoh: aplikasi sering error saat mau klaim saldo",
        )
        tombol_prediksi = st.button("Prediksi", type="primary")

    if tombol_prediksi:
        if not teks.strip():
            st.warning("Teks ulasan masih kosong.")
            st.stop()

        with st.spinner("Memuat model dan memproses..."):
            bundle = ambil_model(model_nama)
            probs, bersih = core.predict_proba(model_nama, bundle, [teks])
        p = probs[0]
        idx = int(p.argmax())
        label = core.LABELS[idx]

        st.markdown(
            f'<div class="hasil" style="--c:{WARNA[label]}">'
            f'<div class="l">Hasil prediksi</div><div class="v">{label.capitalize()}</div>'
            f'<div class="s">Keyakinan {p[idx] * 100:.1f}% &middot; model {model_nama}</div></div>',
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            st.subheader("Distribusi probabilitas kelas")
            st.plotly_chart(bar_probabilitas(p), use_container_width=True, config={"displayModeBar": False})

        if not bersih[0]:
            st.info(
                "Setelah preprocessing teksnya kosong (misalnya hanya berisi angka atau "
                "emoji), jadi hasilnya kurang bisa diandalkan."
            )
        with st.expander("Lihat teks setelah preprocessing"):
            st.code(bersih[0] or "(kosong)", language=None)

        if bandingkan:
            st.write("")
            st.subheader("Perbandingan antar model")
            baris = []
            with st.spinner("Menjalankan semua model..."):
                for nm in core.tersedia():
                    pr, _ = core.predict_proba(nm, ambil_model(nm), [teks])
                    i = int(pr[0].argmax())
                    baris.append(
                        {
                            "Model": nm,
                            "Prediksi": core.LABELS[i].capitalize(),
                            "Keyakinan": float(pr[0][i]),
                        }
                    )
            tab = pd.DataFrame(baris)
            st.dataframe(
                tab,
                hide_index=True,
                use_container_width=True,
                column_config={
                    "Keyakinan": st.column_config.ProgressColumn(
                        format="percent", min_value=0, max_value=1
                    )
                },
            )
            jml = tab["Prediksi"].value_counts()
            st.caption(f"{jml.iloc[0]} dari {len(tab)} model memprediksi {jml.index[0]}.")


# ---------------------------------------------------------------- prediksi batch
else:
    st.title("Prediksi Batch")
    st.caption("Unggah file CSV atau Excel berisi kumpulan ulasan.")
    butuh_model()

    # Simpan file upload ke session_state agar tidak hilang saat pindah halaman
    berkas = st.file_uploader("File data", type=["csv", "xlsx"], label_visibility="collapsed")
    if berkas is not None:
        if st.session_state.get("batch_file_name") != berkas.name:
            try:
                df_baru = pd.read_csv(berkas) if berkas.name.endswith(".csv") else pd.read_excel(berkas)
                if df_baru.empty:
                    st.error("File kosong.")
                    st.stop()
                st.session_state["batch_df_raw"] = df_baru
                st.session_state["batch_file_name"] = berkas.name
                # Reset hasil prediksi lama jika pengguna mengganti file baru
                st.session_state.pop("batch", None)
            except Exception as e:
                st.error(f"File tidak bisa dibaca: {e}")
                st.stop()

    df = st.session_state.get("batch_df_raw")
    nama_file = st.session_state.get("batch_file_name")

    if df is None:
        st.markdown(
            '<div class="catatan">File perlu punya satu kolom teks ulasan. Kolom label '
            "(negatif / netral / positif / others) bersifat opsional, kalau ada dashboard "
            "akan menghitung akurasi dan classification report.</div>",
            unsafe_allow_html=True,
        )
        st.stop()

    with st.container(border=True):
        info_kiri, info_kanan = st.columns([3, 1])
        with info_kiri:
            st.markdown(
                f"**File aktif:** `{nama_file}` &nbsp;&middot;&nbsp; "
                f"{len(df):,} baris terbaca".replace(",", ".")
            )
        with info_kanan:
            if st.button("Hapus / Ganti File", use_container_width=True):
                st.session_state.pop("batch_df_raw", None)
                st.session_state.pop("batch_file_name", None)
                st.session_state.pop("batch", None)
                st.rerun()

        kolom = list(df.columns)
        default_teks = kolom.index("review_text") if "review_text" in kolom else 0
        c1, c2, c3 = st.columns(3)
        with c1:
            kol_teks = st.selectbox("Kolom teks", kolom, index=default_teks)
        with c2:
            kol_label = st.selectbox("Kolom label asli (opsional)", ["(tidak ada)"] + kolom)
        with c3:
            maks = st.number_input("Jumlah baris diproses", 1, len(df), min(len(df), 2000))

        with st.expander("Pratinjau 5 baris pertama data"):
            st.dataframe(df.head(5), use_container_width=True, hide_index=True)

        jalankan_batch = st.button("Jalankan prediksi", type="primary")

    if jalankan_batch:
        sub = df.head(int(maks)).copy()
        teks = sub[kol_teks].fillna("").astype(str).tolist()

        with st.spinner("Memuat model..."):
            bundle = ambil_model(model_nama)
        bar = st.progress(0.0, text="Memproses ulasan")
        probs, _ = core.predict_proba(model_nama, bundle, teks, progress=lambda x: bar.progress(x))
        bar.empty()

        out = sub.copy()
        out["prediksi"] = [core.LABELS[i] for i in probs.argmax(axis=1)]
        out["keyakinan"] = probs.max(axis=1).round(4)
        for j, l in enumerate(core.LABELS):
            out[f"p_{l}"] = probs[:, j].round(4)
        st.session_state["batch"] = {
            "df": out,
            "model": model_nama,
            "kol_label": kol_label,
        }

    hasil = st.session_state.get("batch")
    if hasil is not None:
        out, kol_label = hasil["df"], hasil["kol_label"]
        st.write("")
        st.subheader("Hasil Prediksi Batch")

        hitung = out["prediksi"].value_counts().reindex(core.LABELS, fill_value=0)
        m1, m2, m3 = st.columns(3)
        with m1:
            kpi("Ulasan diproses", f"{len(out):,}".replace(",", "."), f"model {hasil['model']}")
        with m2:
            kpi(
                "Kelas terbanyak",
                hitung.idxmax().capitalize(),
                f"{hitung.max() / len(out) * 100:.1f}% dari data",
            )
        with m3:
            kpi(
                "Rata-rata keyakinan",
                f"{out['keyakinan'].mean() * 100:.1f}%",
                f"{(out['keyakinan'] < 0.6).sum()} ulasan di bawah 60%",
            )

        st.write("")
        g1, g2 = st.columns([1, 1.6], gap="medium")
        with g1:
            with st.container(border=True):
                st.markdown("**Distribusi Hasil**")
                fig = go.Figure(
                    go.Bar(
                        x=[l.capitalize() for l in core.LABELS],
                        y=hitung.values,
                        marker=dict(color=[WARNA[l] for l in core.LABELS], cornerradius=4),
                        text=hitung.values,
                        textposition="outside",
                        cliponaxis=False,
                        hovertemplate="%{x}: <b>%{y:,} ulasan</b><extra></extra>",
                    )
                )
                fig = tata_letak(fig, 285)
                fig.update_xaxes(showgrid=False)
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        with g2:
            with st.container(border=True):
                filt = st.multiselect("Filter kelas", core.LABELS, default=core.LABELS)
                st.dataframe(
                    out[out["prediksi"].isin(filt)].head(500),
                    use_container_width=True,
                    hide_index=True,
                    height=245,
                    column_config={
                        "keyakinan": st.column_config.ProgressColumn(
                            "Keyakinan", format="percent", min_value=0, max_value=1
                        )
                    },
                )

        if kol_label != "(tidak ada)":
            asli = out[kol_label].astype(str).str.lower().str.strip()
            if asli.isin(core.LABELS).all():
                st.write("")
                with st.container(border=True):
                    st.subheader("Evaluasi terhadap label asli")
                    st.metric("Akurasi", f"{accuracy_score(asli, out['prediksi']):.4f}")
                    rep = classification_report(
                        asli, out["prediksi"], labels=core.LABELS, output_dict=True, zero_division=0
                    )
                    st.dataframe(pd.DataFrame(rep).T.round(3), use_container_width=True)
            else:
                st.info(
                    "Kolom label berisi nilai di luar negatif / netral / positif / others, "
                    "jadi evaluasi dilewati."
                )

        st.write("")
        st.download_button(
            "Unduh hasil (CSV)",
            out.to_csv(index=False).encode("utf-8-sig"),
            file_name="hasil_prediksi.csv",
            mime="text/csv",
            type="primary",
        )