import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import joblib
import datetime
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE

# Konfigurasi tampilan aplikasi
st.set_page_config(
    page_title="PMI Donor Blood Dashboard",
    page_icon="🩸",
    layout="wide"
)

# Inisialisasi session_state untuk menyimpan riwayat
if 'kelayakan_history' not in st.session_state:
    st.session_state.kelayakan_history = []
if 'potensi_history' not in st.session_state:
    st.session_state.potensi_history = []

# ======== Style ========
st.markdown("""
    <style>
        /* ... CSS Anda tetap sama ... */
        @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700&display=swap');
        [data-testid="stAppViewContainer"] { background-color: #f8f9fa !important; color: #333333 !important; }
        body { font-family: 'Poppins', sans-serif; }
        h1, h2, h3 { color: #d90429 !important; font-weight: 700; }
        [data-testid="stSidebar"] { background-color: #ffffff; border-right: 2px solid #f0f0f0; }
        [data-testid="stSidebar"] * { color: #333333 !important; }
        [data-testid="stSidebar"] .st-emotion-cache-16txtl3 { color: #d90429 !important; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) span { color: #d90429 !important; font-weight: 700 !important; }
        .stButton>button { background: linear-gradient(90deg, #ef233c, #d90429); color: white !important; border: none; border-radius: 8px; font-weight: 600; padding: 10px 24px; transition: transform 0.3s, box-shadow 0.3s; }
        .stButton>button:hover { transform: scale(1.03); box-shadow: 0px 4px 15px rgba(217, 4, 41, 0.3); }
        .card { background-color: white; padding: 25px 20px; border-radius: 12px; box-shadow: 0px 4px 12px rgba(0,0,0,0.05); border: 1px solid #e0e0e0; margin-bottom: 20px; }
        div[data-testid="stMetricValue"] { color: #d90429; }
        div[data-testid="stMetricLabel"] { color: #555; }
        [data-testid="stWidgetLabel"] div { color: #d90429 !important; font-weight: 600 !important; }
        [data-testid="stNumberInput"] input, [data-testid="stTextInput"] input, div[data-baseweb="select"] > div { background-color: #ffffff !important; color: #333333 !important; border: 1px solid #ced4da !important; }
        div[data-baseweb="select"] span { color: #333333 !important; }
        [data-testid="stNumberInput"] input:focus, [data-testid="stTextInput"] input:focus, [data-testid="stSelectbox"] div[data-baseweb="select"]:focus-within { border-color: #d90429 !important; box-shadow: 0 0 0 2px #ef233c40 !important; }
        [data-testid="stRadio"] span { color: #333333 !important; }
        [data-testid="stRadio"] input[type="radio"] { accent-color: #d90429 !important; }
        [data-testid="stRadio"] label:has(input:checked) span { color: #d90429 !important; font-weight: 700 !important; }
        div[data-testid="stSlider"] div[data-baseweb="slider"] > div:nth-child(2) { background: #d90429 !important; }
        div[data-testid="stSlider"] div[data-baseweb="slider"] > div:nth-child(3) { background: #d90429 !important; }
        [data-testid="stDataFrame"] { border-color: #e0e0e0 !important; }
        [data-testid="stDataFrame"] thead th { background-color: #f1f3f5 !important; color: #d90429 !important; }
        [data-testid="stDataFrame"] tbody td { background-color: #ffffff !important; color: #333333 !important; }
    </style>
""", unsafe_allow_html=True)


# ================== SIDEBAR ==================
with st.sidebar:
    try:
        st.image("assets/images/logo.png", width=150)
    except Exception:
        st.image("https://upload.wikimedia.org/wikipedia/commons/4/4a/Logo_Palang_Merah_Indonesia.svg", width=120)

    st.title("PMI Dashboard")
    menu = st.radio(
        "Pilih Halaman:",
        ["🏠 Beranda", "🧬 Prediksi Kelayakan Pendonor", "📊 Analisis Dataset Transfusi", "🤖 Prediksi Donor Berdasarkan Dataset", "📜 Riwayat Prediksi"],
        label_visibility="collapsed"
    )


# ================== HALAMAN 1 - BERANDA ==================
if menu == "🏠 Beranda":
    st.title("🩸 Dashboard Sistem Prediksi Donor Darah PMI")
    st.markdown("Selamat datang! Platform ini dirancang untuk membantu PMI dalam menganalisis dan memprediksi data donor darah secara efisien.")
    st.divider()
    col1, col2, col3 = st.columns(3)
    with col1: st.metric("Total Donor Terdaftar", "12,840", "↑ 4.2%")
    with col2: st.metric("Pendonor Aktif Bulan Ini", "8,210", "↑ 2.1%")
    with col3: st.metric("Rata-rata Umur Donor", "29.4 Thn")
    st.divider()
    with st.expander("ℹ️ **Tentang Aplikasi Ini**", expanded=True):
        st.markdown("""
        Aplikasi ini memanfaatkan model Machine Learning untuk mencapai dua tujuan utama:
        - **Prediksi Kelayakan:** Menentukan apakah seorang calon pendonor memenuhi syarat berdasarkan kriteria kesehatan standar.
        - **Prediksi Potensi Donor Kembali:** Menganalisis data historis untuk memprediksi kemungkinan seorang pendonor akan berpartisipasi lagi di masa depan.
        **Spesifikasi Teknis:**
        - **Model:** `Gaussian Naive Bayes` (dari file `gaussian_nb_model.pkl`)
        - **Dataset:** `transfusion.data`
        - **Teknologi:** `Streamlit`, `Scikit-learn`, `Joblib`
        """)


# ================== HALAMAN 2 - PREDIKSI KELAYAKAN ==================
elif menu == "🧬 Prediksi Kelayakan Pendonor":
    st.title("🩺 Cek Kelayakan Calon Pendonor")
    st.markdown("Masukkan data calon pendonor di bawah ini untuk memprediksi kelayakannya.")

    with st.form("kelayakan_form"):
        col1, col2 = st.columns(2)
        with col1:
            umur = st.number_input("Usia (tahun)", 17, 65, 25)
            berat = st.number_input("Berat Badan (kg)", 40, 150, 55)
            tekanan = st.number_input("Tekanan Darah Sistolik (mmHg)", 90, 180, 120)
        with col2:
            hb = st.number_input("Kadar Hemoglobin (g/dL)", 10.0, 18.0, 13.5, step=0.1)
            gol_darah = st.selectbox("Golongan Darah", ["A", "B", "AB", "O"])
            donor_sebelum = st.radio("Pernah Donor Sebelumnya?", ["Belum Pernah", "Ya, Pernah"], horizontal=True)
        submitted = st.form_submit_button("🔍 Prediksi Kelayakan")

    if submitted:
        st.divider()
        st.subheader("📋 Hasil Prediksi Kelayakan")
        is_layak = (17 <= umur <= 60 and berat >= 45 and 12.5 <= hb <= 17.0 and 110 <= tekanan <= 160)
        
        if is_layak:
            hasil = "LAYAK"
            st.success(f"✅ **{hasil}** - Calon pendonor memenuhi kriteria dasar untuk melakukan donor darah.")
            st.balloons()
        else:
            hasil = "TIDAK LAYAK"
            st.error(f"❌ **{hasil}** - Calon pendonor tidak memenuhi satu atau lebih kriteria dasar.")
        
        now = datetime.datetime.now().strftime("%d-%m-%Y %H:%M:%S")
        st.session_state.kelayakan_history.insert(0, {
            "Waktu": now, "Usia": umur, "Berat (kg)": berat,
            "Tekanan": tekanan, "Hb (g/dL)": hb, "Hasil": hasil
        })
        st.info("Catatan: Prediksi ini berdasarkan kriteria umum PMI.")
        st.info("Riwayat prediksi ini telah disimpan. Anda dapat melihatnya di halaman 'Riwayat Prediksi'.")


# ================== HALAMAN 3 - ANALISIS DATASET ==================
elif menu == "📊 Analisis Dataset Transfusi":
    st.title("📈 Analisis Mendalam Dataset Transfusi")
    st.markdown("Visualisasi data dari `transfusion.data` untuk mendapatkan wawasan.")

    try:
        data = pd.read_csv("transfusion.data")
        data.columns = ["Recency", "Frequency", "Monetary", "Time", "Donated"]

        with st.container():
            st.subheader("🔍 Sampel Data")
            st.dataframe(data.head(), use_container_width=True)
        
        st.divider()

        # --- Grafik 1: Distribusi Sebelum SMOTE ---
        st.subheader("📊 Distribusi Kelas Sebelum Diseimbangkan")
    
        fig_before, ax_before = plt.subplots(figsize=(6, 3))
        
        sns.countplot(x="Donated", data=data, palette="Reds_r", ax=ax_before)
        ax_before.set_title("Distribusi Asli (Imbalanced)")
        ax_before.set_xlabel("Status Donasi Kembali")
        ax_before.set_ylabel("Jumlah")
        st.pyplot(fig_before)
        with st.expander("Lihat Penjelasan Grafik"):
            st.info(
                """
                **Penjelasan:**
                Grafik ini menunjukkan jumlah data asli untuk setiap kelas. Terlihat jelas bahwa jumlah pendonor yang **tidak berdonasi kembali (0)** jauh lebih banyak daripada yang **berdonasi kembali (1)**. Kondisi ini disebut **Dataset Tidak Seimbang (Imbalanced)**.
                """
            )
        
        st.divider()

        # --- Grafik 2: Distribusi Sesudah SMOTE ---
        st.subheader("⚖️ Distribusi Kelas Setelah Diseimbangkan (SMOTE)")
        
        X = data.drop("Donated", axis=1)
        y = data["Donated"]
        X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        smote = SMOTE(random_state=42)
        _, y_train_res = smote.fit_resample(X_train, y_train)

        fig_after, ax_after = plt.subplots(figsize=(6, 3))
        
        sns.countplot(x=y_train_res, palette="Reds_r", ax=ax_after)
        ax_after.set_title("Distribusi Setelah SMOTE pada Data Latih")
        ax_after.set_xlabel("Status Donasi Kembali")
        ax_after.set_ylabel("Jumlah")
        st.pyplot(fig_after)
        with st.expander("Lihat Penjelasan Grafik"):
            st.info(
                """
                **Penjelasan:**
                Grafik ini menunjukkan distribusi kelas pada data latih **setelah** diterapkan SMOTE. Jumlah data untuk kelas minoritas ('Donor' = 1) telah ditingkatkan secara sintetis hingga **jumlahnya sama** dengan kelas mayoritas ('Tidak Donor' = 0).
                
                **Tujuan:** Proses ini memastikan model machine learning dapat mempelajari pola dari kedua kelas secara adil, tanpa bias terhadap kelas yang lebih dominan.
                """
            )

        st.divider()
        
        # --- Grafik 3: Korelasi Antar Fitur ---
        st.subheader("🔗 Korelasi Antar Fitur")
        
        fig_corr, ax_corr = plt.subplots(figsize=(6, 4))
        
        sns.heatmap(data.corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax_corr)
        ax_corr.set_title("Heatmap Korelasi Antar Variabel")
        st.pyplot(fig_corr)
        with st.expander("Lihat Penjelasan Grafik"):
            st.info(
                """
                **Penjelasan:**
                Heatmap ini menunjukkan hubungan antar variabel pada dataset asli.
                - **Recency** memiliki korelasi negatif (-0.28): Semakin lama seseorang tidak mendonor, semakin kecil kemungkinan ia akan berdonasi lagi.
                - **Frequency** memiliki korelasi positif (0.22): Semakin sering seseorang berdonasi, semakin besar kemungkinan ia akan berdonasi lagi.
                """
            )

    except FileNotFoundError:
        st.error("❌ **File `transfusion.data` tidak ditemukan!** Pastikan file berada di direktori yang sama.")

        
# ================== HALAMAN 4 - PREDIKSI DATASET ==================
elif menu == "🤖 Prediksi Donor Berdasarkan Dataset":
    st.title("🧠 Prediksi Potensi Donor Kembali (Model Tersimpan)")
    st.markdown("Gunakan model **Gaussian Naive Bayes** yang telah dilatih untuk memprediksi.")
    try:
        model = joblib.load("gaussian_nb_model.pkl")
        st.subheader("📈 Performa Model pada Data Uji")
        data = pd.read_csv("transfusion.data")
        data.columns = ["Recency", "Frequency", "Monetary", "Time", "Donated"]
        X = data.drop("Donated", axis=1); y = data["Donated"]
        _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        y_pred = model.predict(X_test)

        col1, col2 = st.columns([1, 2])
        with col1:
            acc = accuracy_score(y_test, y_pred) * 100
            st.metric("🎯 Akurasi", f"{acc:.2f}%")
            st.text("Confusion Matrix:")
            fig, ax = plt.subplots()
            sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Reds', ax=ax)
            ax.set_xlabel("Prediksi Model"); ax.set_ylabel("Aktual")
            st.pyplot(fig, use_container_width=True)
            with st.expander("🔍 Cara Membaca Confusion Matrix"):
                 st.markdown("""
                Confusion Matrix adalah tabel yang merangkum hasil prediksi model pada data uji.
                - **Kiri Atas (True Negative):** Jumlah pendonor yang **benar** diprediksi **TIDAK** akan berdonasi kembali.
                - **Kanan Bawah (True Positive):** Jumlah pendonor yang **benar** diprediksi **AKAN** berdonasi kembali.
                - **Kanan Atas (False Positive):** Jumlah pendonor yang **salah** diprediksi **AKAN** berdonasi, padahal sebenarnya tidak. *(Kesalahan Tipe I)*
                - **Kiri Bawah (False Negative):** Jumlah pendonor yang **salah** diprediksi **TIDAK** akan berdonasi, padahal sebenarnya mereka berdonasi. *(Kesalahan Tipe II - Potensi donor terlewatkan)*
                """)
        with col2:
            st.text("Laporan Klasifikasi:")
            st.code(classification_report(y_test, y_pred, target_names=['Tidak Donor', 'Donor']))
            with st.expander("💡 Cara Membaca Laporan Klasifikasi"):
                st.markdown("""
                Laporan ini memberikan rincian performa model untuk setiap kelas (`Tidak Donor` dan `Donor`).
                - **Precision:** Dari semua yang diprediksi sebagai suatu kelas, berapa persen yang prediksinya benar?
                  - *Contoh: Precision untuk kelas "Donor" yang tinggi berarti jika model memprediksi seseorang akan berdonasi, kemungkinan besar prediksi itu benar.*
                - **Recall (Sensitivity):** Dari semua data yang seharusnya masuk dalam suatu kelas, berapa persen yang berhasil ditemukan oleh model?
                  - *Contoh: Recall untuk kelas "Donor" yang tinggi berarti model pandai menemukan hampir semua orang yang sebenarnya akan berdonasi kembali.*
                - **F1-Score:** Rata-rata harmonik dari Precision dan Recall. Angka ini bagus untuk melihat performa model secara keseluruhan yang menyeimbangkan kedua metrik tersebut.
                - **Support:** Jumlah data aktual untuk setiap kelas yang ada di dalam data uji.
                """)

        st.divider()
        st.subheader("🩸 Uji Coba Prediksi Baru")
        with st.form("prediction_form_ml"):
            c1, c2 = st.columns(2)
            with c1:
                recency = st.slider("Recency (Bulan sejak donor terakhir)", 0, 80, 5)
                frequency = st.slider("Frequency (Jumlah total donor)", 1, 50, 3)
            with c2:
                monetary = st.slider("Monetary (Total darah cc)", 250, 12500, 750)
                time = st.slider("Time (Bulan sejak donor pertama)", 2, 100, 20)
            predict_button = st.form_submit_button("🔮 Prediksi Potensi Donor")

        if predict_button:
            inputs = [[recency, frequency, monetary, time]]
            prediction = model.predict(inputs)[0]
            probability = model.predict_proba(inputs)[0]
            
            if prediction == 1:
                hasil = "Berpotensi Tinggi"
                st.success(f"✅ **{hasil}** untuk donor kembali (Probabilitas: {probability[1]:.2%}).")
            else:
                hasil = "Berpotensi Rendah"
                st.warning(f"⚠️ **{hasil}** untuk donor kembali (Probabilitas: {probability[0]:.2%}).")

            now = datetime.datetime.now().strftime("%d-%m-%Y %H:%M:%S")
            st.session_state.potensi_history.insert(0, {
                "Waktu": now, "Recency": recency, "Frequency": frequency,
                "Monetary": monetary, "Time": time, "Hasil Prediksi": hasil
            })
            st.info("Riwayat prediksi ini telah disimpan. Anda dapat melihatnya di halaman 'Riwayat Prediksi'.")
    except FileNotFoundError as e:
        if "gaussian_nb_model.pkl" in str(e): st.error("❌ **File model `gaussian_nb_model.pkl` tidak ditemukan!**")
        else: st.error(f"❌ **File data `transfusion.data` tidak ditemukan!**")
    except Exception as e:
        st.error(f"Terjadi kesalahan: {e}")

# ================== HALAMAN 5 - RIWAYAT PREDIKSI ==================
elif menu == "📜 Riwayat Prediksi":
    st.title("📜 Riwayat Prediksi")
    st.markdown("Halaman ini menampilkan semua riwayat prediksi yang telah Anda lakukan selama sesi ini.")
    st.divider()

    st.subheader("📋 Riwayat Prediksi Kelayakan Pendonor")
    if st.session_state.kelayakan_history:
        if st.button("Hapus Riwayat Kelayakan", key="hapus_kelayakan"):
            st.session_state.kelayakan_history = []
            st.experimental_rerun()
        history_kelayakan_df = pd.DataFrame(st.session_state.kelayakan_history)
        st.dataframe(history_kelayakan_df, use_container_width=True)
    else:
        st.info("Belum ada riwayat prediksi kelayakan yang tersimpan.")

    st.divider()

    st.subheader("🧠 Riwayat Prediksi Potensi Donor Kembali")
    if st.session_state.potensi_history:
        if st.button("Hapus Riwayat Potensi", key="hapus_potensi"):
            st.session_state.potensi_history = []
            st.experimental_rerun()
        history_potensi_df = pd.DataFrame(st.session_state.potensi_history)
        st.dataframe(history_potensi_df, use_container_width=True)
    else:
        st.info("Belum ada riwayat prediksi potensi donor yang tersimpan.")

#================== FOOTER ================== 
st.divider()
footer_markdown = """
<div style="text-align: center; color: #888; font-size: 0.9em;">
    <p>© 2025 Palang Merah Indonesia<br>
    Dikembangkan dengan ❤️ menggunakan Streamlit</p>
</div>
"""
st.markdown(footer_markdown, unsafe_allow_html=True)