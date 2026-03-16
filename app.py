import streamlit as st
import pandas as pd
import joblib
import numpy as np
from scipy.sparse import hstack
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import seaborn as sns

# --- KONFIGURASI HALAMAN ---
st.set_page_config(page_title="Analisis Sentimen Golput 2024", layout="wide")

# --- 1. LOAD ASSETS (OTAK AI) ---
@st.cache_resource
def load_assets():
    # Pastikan nama file ini sesuai dengan yang kamu download dari Colab
    rf = joblib.load('model_rf.pkl')
    svm = joblib.load('model_svm.pkl')
    tfidf = joblib.load('vectorizer.pkl')
    scaler = joblib.load('scaler_polarity.pkl')
    return rf, svm, tfidf, scaler

# --- 2. LOAD KAMUS (LEXICON) ---
@st.cache_data
def load_lexicon():
    # Membaca file kamus positif dan negatif
    try:
        with open('positive.txt', 'r') as f:
            pos = [line.strip() for line in f.readlines() if line.strip()]
        with open('negative.txt', 'r') as f:
            neg = [line.strip() for line in f.readlines() if line.strip()]
    except FileNotFoundError:
        st.error("File positive.txt atau negative.txt tidak ditemukan di folder!")
        return {}

    lexicon = {word: 1 for word in pos}
    lexicon.update({word: -1 for word in neg})
    
    # Custom lexicon tambahan (sesuai modeling5.py kamu)
    custom = {
   # --- KELOMPOK POSITIF (Mendukung/Aksi Golput) ---
        'golput': 1,        # Karena penelitianmu mendukung golput = positif
        'suka': 1,
        'setuju': 1,
        'mendukung': 1,
        'mantap': 1,
        'bebas': 1,
        'hak': 1,
        'benar': 1,
        'baik': 1,
        'memang': 1,
        'ikut': 1,          # Ikut golput
        'menang': 1,

        # --- KELOMPOK NEGATIF (Menolak Golput / Mengajak Memilih) ---
        'nyoblos': -1,      # Lawan dari golput
        'pilih': -1,        # Memilih kandidat = tidak golput
        'suara': -1,
        'pemilu': -1,
        'dukung': -1,       # Jika konteksnya dukung paslon
        'jangan': -1,       # Biasanya "jangan golput"
        'tidak': -1,
        'enggak': -1,
        'bukan': -1,
        'curang': -1,
        'kalah': -1,
        'rugi': -1,
        'haram': -1,
        'tolak': -1,
        'benci': -1
}
    lexicon.update(custom)
    return lexicon

# --- 3. FUNGSI HITUNG POLARITY ---
def get_polarity_score(text, lexicon):
    tokens = str(text).lower().split()
    score = sum(lexicon.get(token, 0) for token in tokens)
    return score

# Inisialisasi Model & Kamus
try:
    rf, svm, tfidf, scaler = load_assets()
    lexicon = load_lexicon()
except Exception as e:
    st.error(f"Gagal memuat model: {e}")

# --- SIDEBAR NAVIGASI ---
st.sidebar.title("Menu Utama")
page = st.sidebar.radio("Pilih Halaman:", ["📊 Dashboard Visualisasi", "🔍 Uji Sentimen (Hybrid)"])

# --- HALAMAN 1: DASHBOARD ---
if page == "📊 Dashboard Visualisasi":
    st.header("📊 Dashboard Analisis Sentimen Golput 2024")
    
    try:
        df = pd.read_csv('data_sentimen_final.csv')
        
        # Row 1: Statistik Utama
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Sampel Data")
            df_display = df[['Text Filtering', 'sentimen']].head(10).copy()
        
        # Fungsi untuk mengubah list/string list menjadi string bersih
        def clean_list_format(text):
            if isinstance(text, str):
                # Menghilangkan [ ] ' dan , jika teksnya berbentuk string "[ 'a', 'b' ]"
                import ast
                try:
                    # Mengubah string "[...]" menjadi list asli
                    actual_list = ast.literal_eval(text)
                    return " ".join(actual_list)
                except:
                    # Jika gagal (bukan format list), bersihkan manual
                    return text.replace("[", "").replace("]", "").replace("'", "").replace(",", "")
            elif isinstance(text, list):
                return " ".join(text)
            return text

        # Terapkan pembersihan ke kolom Text Filtering
        df_display['Text Filtering'] = df_display['Text Filtering'].apply(clean_list_format)
        
        # Tampilkan tabel yang sudah bersih
        st.dataframe(df_display, use_container_width=True)
          
            
        with col2:
            st.subheader("Distribusi Sentimen")
            fig, ax = plt.subplots()
            sns.countplot(x='sentimen', data=df, palette='viridis', ax=ax)
            st.pyplot(fig)
          

        # --- TAMBAHAN: INFORMASI DATASET ---
        st.divider()
        st.subheader("📈 Informasi Dataset (Train & Test)")
        
        # Simulasi total data (Sesuaikan dengan angka di skripsimu)
        # Misal: Total 1000 data, Split 80:20
        total_data = len(df)
        train_size = int(0.8 * total_data) # Ubah 0.8 sesuai split-mu (misal 0.7 atau 0.8)
        test_size = total_data - train_size
        
        # Tampilkan Metrik Angka
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Data", f"{total_data} Tweet")
        m2.metric("Data Latih (Train)", f"{train_size}")
        m3.metric("Data Uji (Test)", f"{test_size}")
        
        # Visualisasi Pie Chart Split Data
        fig_split, ax_split = plt.subplots(figsize=(3, 4))
        labels = ['Data Latih', 'Data Uji']
        sizes = [train_size, test_size]
        colors = ['#ff9999','#66b3ff']
        
        ax_split.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90, colors=colors)
        ax_split.axis('equal')  # Agar lingkaran sempurna
        
        col_pie1, col_pie2 = st.columns([1, 1])
        with col_pie1:
            st.write("Proporsi Pembagian Data:")
            st.pyplot(fig_split)
     


        # Row 2: Word Cloud
        st.divider()
        st.subheader("☁️ Word Cloud (Kata Paling Sering Muncul)")
        sent_choice = st.selectbox("Pilih kategori sentimen untuk Word Cloud:", ["positif", "negatif", "netral"])
        
        # Filter teks berdasarkan pilihan
        text_data = df[df['sentimen'] == sent_choice]['text_for_tfidf'].dropna()
        if not text_data.empty:
            text_wc = " ".join(text_data)
            wc = WordCloud(width=800, height=400, background_color='white').generate(text_wc)
            fig_wc, ax_wc = plt.subplots(figsize=(10, 5))
            ax_wc.imshow(wc, interpolation='bilinear')
            ax_wc.axis('off')
            st.pyplot(fig_wc)
        else:
            st.warning("Data teks untuk sentimen ini tidak ditemukan.")
            
    except Exception as e:
        st.error(f"Gagal memuat data CSV: {e}")

# --- HALAMAN 2: UJI SENTIMEN ---
else:
    st.header("🔍 Uji Sentimen Teks Baru")
    st.write("Sistem ini memprediksi sentimen menggunakan metode Hybrid (TF-IDF + Polarity Score).")
    
    user_input = st.text_area("Masukkan komentar/tweet yang ingin diuji:", placeholder="Contoh: Saya akan menggunakan hak pilih saya...")
    
    model_choice = st.selectbox("Pilih Model Prediksi:", ["Random Forest (Akurasi 97%)", "SVM (Akurasi 84%)"])
    
    if st.button("Analisis Sekarang"):
        if user_input:
            # Step 1: Transformasi TF-IDF
            vec_input = tfidf.transform([user_input])
            
            # Step 2: Hitung Polarity & Scaling
            pol_score = get_polarity_score(user_input, lexicon)
            pol_scaled = scaler.transform([[pol_score]])
            
            # Step 3: Gabungkan Fitur (Hybrid)
            X_final = hstack([vec_input, pol_scaled])
            
            # Step 4: Prediksi sesuai pilihan model
            if "Random Forest" in model_choice:
                prediction = rf.predict(X_final)[0]
            else:
                prediction = svm.predict(X_final)[0]
            
            # Tampilkan Hasil Utama
            st.divider()
            st.subheader("Hasil Analisis:")
            
            if prediction == "positif":
                st.error(f"### Sentimen Terdeteksi: **{prediction.upper()}**")
                # PENGINGAT UNTUK POSITIF
                st.write("**Keterangan:** Teks ini dikategorikan **Positif** karena mengandung pernyataan yang **Mendukung/Melakukan tindakan Golput**.")
                
            elif prediction == "negatif":
                st.success(f"### Sentimen Terdeteksi: **{prediction.upper()}**")
                # PENGINGAT UNTUK NEGATIF
                st.write("**Keterangan:** Teks ini dikategorikan **Negatif** karena mengandung pernyataan yang **Menolak Golput / Mengajak menggunakan hak suara**.")
                
            else:
                st.info(f"### Sentimen Terdeteksi: **{prediction.upper()}**")
                # PENGINGAT UNTUK NETRAL
                st.write("**Keterangan:** Teks bersifat **Netral**. Tidak menunjukkan dukungan atau penolakan yang jelas terhadap tindakan Golput.")
            
            # Tampilkan Detail Skor (Tetap ada di bawahnya)
            col_a, col_b = st.columns(2)
            # col_a.metric("Lexicon Polarity Score", pol_score)
            # col_b.write("Skor ini dihitung berdasarkan bobot kata di kamus Lexicon Hybrid.")