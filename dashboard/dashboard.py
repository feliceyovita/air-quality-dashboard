import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import streamlit as st
from pathlib import Path

sns.set(style="whitegrid")

st.set_page_config(
    page_title="Air Quality Dashboard",
    page_icon="🌫️",
    layout="wide"
)


# ============================================================
# LOAD DATA
# ============================================================

@st.cache_data
def load_data():
    base_dir = Path(__file__).parent
    data_path = base_dir / "all_data.csv"
    df = pd.read_csv(data_path)
    df["datetime"] = pd.to_datetime(df["datetime"])
    df.sort_values("datetime", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def create_monthly_pm25_df(df):
    if df.empty:
        return pd.DataFrame(columns=["datetime", "avg_pm25"])

    monthly_df = (
        df.resample(rule="ME", on="datetime")["PM2.5"]
        .mean()
        .reset_index()
    )
    monthly_df.rename(columns={"PM2.5": "avg_pm25"}, inplace=True)
    return monthly_df


def create_weather_corr_df(df):
    cols = ["PM2.5", "TEMP", "DEWP", "WSPM"]
    available_cols = [col for col in cols if col in df.columns]

    if df.empty or len(available_cols) < 2:
        return pd.DataFrame()

    return df[available_cols].corr()


def create_kategori_df(df):
    if df.empty:
        return pd.DataFrame(columns=["kategori", "jumlah"])

    def categorize_pm25(x):
        if pd.isna(x):
            return "Tidak Diketahui"
        elif x <= 50:
            return "Baik"
        elif x <= 100:
            return "Sedang"
        else:
            return "Tidak Sehat"

    temp_df = df.copy()
    temp_df["kategori_udara"] = temp_df["PM2.5"].apply(categorize_pm25)

    kategori_df = temp_df["kategori_udara"].value_counts().reset_index()
    kategori_df.columns = ["kategori", "jumlah"]
    return kategori_df


def create_station_pm25_df(df):
    if df.empty:
        return pd.DataFrame(columns=["station", "avg_pm25"])

    station_df = (
        df.groupby("station")["PM2.5"]
        .mean()
        .sort_values(ascending=False)
        .reset_index()
    )
    station_df.rename(columns={"PM2.5": "avg_pm25"}, inplace=True)
    return station_df


def format_filter_caption(selected_station, start_date, end_date):
    station_text = selected_station if selected_station != "Semua Stasiun" else "Semua Stasiun"
    return (
        f"**Periode aktif:** {start_date.strftime('%d %b %Y')} s.d. {end_date.strftime('%d %b %Y')}  \n"
        f"**Stasiun aktif:** {station_text}"
    )


def get_corr_strength(value):
    abs_val = abs(value)
    if abs_val < 0.20:
        return "sangat lemah"
    elif abs_val < 0.40:
        return "lemah"
    elif abs_val < 0.60:
        return "sedang"
    elif abs_val < 0.80:
        return "kuat"
    else:
        return "sangat kuat"


def get_corr_direction(value):
    return "positif" if value > 0 else "negatif"


def get_date_span_text(df):
    if df.empty:
        return "-"
    min_dt = df["datetime"].min().strftime("%d %b %Y")
    max_dt = df["datetime"].max().strftime("%d %b %Y")
    return f"{min_dt} - {max_dt}"


# ============================================================
# LOAD
# ============================================================

all_df = load_data()

min_date = all_df["datetime"].min().date()
max_date = all_df["datetime"].max().date()

with st.sidebar:
    st.markdown("## 🌫️ Air Quality Dashboard")
    st.caption("Dashboard ini menampilkan analisis kualitas udara berdasarkan filter waktu dan stasiun.")

    st.markdown("### Filter Rentang Waktu")
    date_range = st.date_input(
        "Pilih Rentang Tanggal",
        min_value=min_date,
        max_value=max_date,
        value=(min_date, max_date)
    )

    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range
    else:
        start_date = end_date = date_range

    st.markdown("### Filter Stasiun")
    all_stations = ["Semua Stasiun"] + sorted(all_df["station"].dropna().unique().tolist())
    selected_station = st.selectbox("Pilih Stasiun", all_stations)

# datetime full-day
start_date_dt = pd.to_datetime(start_date)
end_date_dt = pd.to_datetime(end_date) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)

date_mask = (
    (all_df["datetime"] >= start_date_dt) &
    (all_df["datetime"] <= end_date_dt)
)

date_filtered_df = all_df[date_mask].copy()

main_df = date_filtered_df.copy()
if selected_station != "Semua Stasiun":
    main_df = main_df[main_df["station"] == selected_station].copy()

monthly_pm25_df = create_monthly_pm25_df(main_df)
weather_corr_df = create_weather_corr_df(main_df)
kategori_df = create_kategori_df(main_df)
station_pm25_df = create_station_pm25_df(date_filtered_df)

# sidebar summary
with st.sidebar:
    st.markdown("---")
    st.markdown("### Ringkasan Data Terfilter")
    st.write(f"**Jumlah data:** {len(main_df):,}")
    st.write(f"**Rentang data:** {get_date_span_text(main_df)}")
    if len(main_df) < 50 and len(main_df) > 0:
        st.warning("Data terfilter relatif sedikit. Interpretasi perlu hati-hati.")

# ============================================================
# HEADER
# ============================================================

st.title("🌫️ Air Quality Dashboard")
st.markdown("Analisis interaktif kualitas udara berdasarkan data PM2.5, cuaca, waktu, dan lokasi stasiun.")
st.info(
    "📌 **Catatan filter:** Pertanyaan 1, 2, dan 3 mengikuti filter tanggal **dan** stasiun. "
    "Pertanyaan 4 membandingkan **semua stasiun** tetapi tetap mengikuti filter tanggal."
)
st.markdown(format_filter_caption(selected_station, start_date_dt, end_date_dt))
st.markdown("---")

if main_df.empty:
    st.warning("Tidak ada data yang cocok dengan filter yang dipilih.")
    st.stop()

# ============================================================
# METRICS
# ============================================================

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("📊 Rata-rata PM2.5", f"{main_df['PM2.5'].mean():.2f}")

with col2:
    st.metric("📈 PM2.5 Tertinggi", f"{main_df['PM2.5'].max():.2f}")

with col3:
    st.metric("📉 PM2.5 Terendah", f"{main_df['PM2.5'].min():.2f}")

with col4:
    st.metric("📁 Total Data", f"{len(main_df):,}")

st.markdown("---")

# ============================================================
# PERTANYAAN 1
# ============================================================

st.subheader("Pertanyaan 1: Tren Rata-rata PM2.5 per Bulan")

if monthly_pm25_df.empty:
    st.warning("Tidak ada data tren bulanan untuk filter yang dipilih.")
else:
    fig, ax = plt.subplots(figsize=(14, 5))

    ax.plot(
        monthly_pm25_df["datetime"],
        monthly_pm25_df["avg_pm25"],
        marker="o",
        markersize=4,
        linewidth=1.8
    )

    max_idx = monthly_pm25_df["avg_pm25"].idxmax()
    min_idx = monthly_pm25_df["avg_pm25"].idxmin()

    ax.scatter(
        monthly_pm25_df.loc[max_idx, "datetime"],
        monthly_pm25_df.loc[max_idx, "avg_pm25"],
        color="red",
        s=80,
        zorder=5,
        label="Tertinggi"
    )
    ax.scatter(
        monthly_pm25_df.loc[min_idx, "datetime"],
        monthly_pm25_df.loc[min_idx, "avg_pm25"],
        color="green",
        s=80,
        zorder=5,
        label="Terendah"
    )

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.xticks(rotation=45)
    ax.set_xlabel("Bulan")
    ax.set_ylabel("Rata-rata PM2.5 (µg/m³)")
    ax.set_title("Tren Rata-rata PM2.5 Bulanan")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)

    peak_row = monthly_pm25_df.loc[max_idx]
    low_row = monthly_pm25_df.loc[min_idx]

    st.info(
        f"💡 **Insight:** Pada filter yang dipilih, rata-rata PM2.5 bulanan tertinggi terjadi pada "
        f"**{peak_row['datetime'].strftime('%b %Y')}** sebesar **{peak_row['avg_pm25']:.2f} µg/m³**, "
        f"sedangkan nilai terendah terjadi pada **{low_row['datetime'].strftime('%b %Y')}** sebesar "
        f"**{low_row['avg_pm25']:.2f} µg/m³**. Ini menunjukkan bahwa tingkat polusi bulanan dapat "
        f"berfluktuasi cukup jelas antarperiode."
    )

st.markdown("---")

# ============================================================
# PERTANYAAN 2
# ============================================================

st.subheader("Pertanyaan 2: Hubungan Faktor Cuaca dengan Konsentrasi PM2.5")

col1, col2 = st.columns(2)

with col1:
    if weather_corr_df.empty:
        st.warning("Data korelasi tidak tersedia.")
    else:
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(
            weather_corr_df,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            ax=ax,
            linewidths=0.5
        )
        ax.set_title("Matriks Korelasi")
        plt.tight_layout()
        st.pyplot(fig)

with col2:
    sample_df = main_df.sample(min(2000, len(main_df)), random_state=42)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.regplot(
        data=sample_df,
        x="WSPM",
        y="PM2.5",
        scatter_kws={"alpha": 0.3, "s": 12},
        line_kws={"linewidth": 2},
        ax=ax
    )
    ax.set_xlabel("Kecepatan Angin (WSPM)")
    ax.set_ylabel("PM2.5 (µg/m³)")
    ax.set_title("PM2.5 vs Kecepatan Angin")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)

if not weather_corr_df.empty and "WSPM" in weather_corr_df.index and "PM2.5" in weather_corr_df.columns:
    corr_value = weather_corr_df.loc["WSPM", "PM2.5"]
    arah = get_corr_direction(corr_value)
    kekuatan = get_corr_strength(corr_value)

    st.info(
        f"💡 **Insight:** Berdasarkan data yang difilter, hubungan antara kecepatan angin (WSPM) "
        f"dan PM2.5 bersifat **{arah}** dengan kekuatan **{kekuatan}** "
        f"({corr_value:.2f}). Ini berarti ketika kecepatan angin meningkat, konsentrasi PM2.5 "
        f"cenderung {'menurun' if corr_value < 0 else 'meningkat'}, meskipun hubungannya "
        f"tidak terlalu kuat."
    )

st.markdown("---")

# ============================================================
# PERTANYAAN 3
# ============================================================

st.subheader("Pertanyaan 3: Distribusi Kategori Kualitas Udara")

if kategori_df.empty:
    st.warning("Tidak ada data kategori kualitas udara.")
else:
    col1, col2 = st.columns(2)

    colors_cat = {
        "Baik": "#2ecc71",
        "Sedang": "#f39c12",
        "Tidak Sehat": "#e74c3c",
        "Tidak Diketahui": "#95a5a6"
    }

    with col1:
        fig, ax = plt.subplots(figsize=(6, 5))
        bars = ax.bar(
            kategori_df["kategori"],
            kategori_df["jumlah"],
            color=[colors_cat.get(k, "#95a5a6") for k in kategori_df["kategori"]],
            edgecolor="white"
        )
        ax.set_title("Jumlah Data per Kategori Udara")
        ax.set_xlabel("Kategori")
        ax.set_ylabel("Jumlah Data")

        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(kategori_df["jumlah"]) * 0.01,
                f"{int(bar.get_height()):,}",
                ha="center",
                va="bottom",
                fontsize=10
            )

        plt.tight_layout()
        st.pyplot(fig)

    with col2:
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.pie(
            kategori_df["jumlah"],
            labels=kategori_df["kategori"],
            autopct="%1.1f%%",
            colors=[colors_cat.get(k, "#95a5a6") for k in kategori_df["kategori"]],
            startangle=140
        )
        ax.set_title("Proporsi Kategori Kualitas Udara")
        plt.tight_layout()
        st.pyplot(fig)

    kategori_terbanyak = kategori_df.iloc[0]
    st.info(
        f"💡 **Insight:** Pada filter yang dipilih, kategori kualitas udara yang paling dominan adalah "
        f"**{kategori_terbanyak['kategori']}** dengan jumlah **{int(kategori_terbanyak['jumlah']):,}** data. "
        f"Hal ini menunjukkan bahwa mayoritas observasi pada subset data ini berada pada kategori tersebut."
    )

st.markdown("---")

# ============================================================
# PERTANYAAN 4
# ============================================================

st.subheader("Pertanyaan 4: Perbandingan Rata-rata PM2.5 antar Stasiun")
st.caption("Visualisasi ini membandingkan semua stasiun pada rentang tanggal yang dipilih.")

if station_pm25_df.empty:
    st.warning("Tidak ada data stasiun untuk rentang tanggal yang dipilih.")
else:
    fig, ax = plt.subplots(figsize=(12, 5))

    colors_station = [
        "#E74C3C" if i == 0 else "#90CAF9"
        for i in range(len(station_pm25_df))
    ]

    bars = ax.bar(
        station_pm25_df["station"],
        station_pm25_df["avg_pm25"],
        color=colors_station,
        edgecolor="white"
    )

    ax.set_title("Rata-rata Konsentrasi PM2.5 per Stasiun")
    ax.set_xlabel("Stasiun")
    ax.set_ylabel("Rata-rata PM2.5 (µg/m³)")
    plt.xticks(rotation=45, ha="right")
    ax.grid(axis="y", alpha=0.3)

    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{bar.get_height():.1f}",
            ha="center",
            va="bottom",
            fontsize=9
        )

    plt.tight_layout()
    st.pyplot(fig)

    top_station = station_pm25_df.iloc[0]
    low_station = station_pm25_df.iloc[-1]

    st.info(
        f"💡 **Insight:** Pada rentang waktu yang dipilih, stasiun **{top_station['station']}** memiliki "
        f"rata-rata PM2.5 tertinggi yaitu **{top_station['avg_pm25']:.2f} µg/m³**, sedangkan stasiun "
        f"**{low_station['station']}** memiliki rata-rata terendah yaitu **{low_station['avg_pm25']:.2f} µg/m³**. "
        f"Ini menunjukkan adanya perbedaan tingkat polusi antar lokasi pengamatan."
    )

st.markdown("---")

# ============================================================
# KESIMPULAN
# ============================================================

st.subheader("📝 Kesimpulan Utama")

top_kategori = kategori_df.iloc[0]["kategori"] if not kategori_df.empty else "-"
avg_pm25 = main_df["PM2.5"].mean()

if not weather_corr_df.empty and "WSPM" in weather_corr_df.index and "PM2.5" in weather_corr_df.columns:
    corr_value = weather_corr_df.loc["WSPM", "PM2.5"]
    arah = get_corr_direction(corr_value)
    kekuatan = get_corr_strength(corr_value)
    corr_text = f"Hubungan WSPM dengan PM2.5 bersifat {arah} dengan kekuatan {kekuatan} ({corr_value:.2f})."
else:
    corr_text = "Hubungan WSPM dengan PM2.5 tidak dapat dihitung pada filter ini."

st.success(
    f"""
    Berdasarkan filter yang dipilih, dashboard ini menunjukkan bahwa:
    
    1. Rata-rata konsentrasi PM2.5 pada subset data ini adalah **{avg_pm25:.2f} µg/m³**.  
    2. Pola PM2.5 bulanan menunjukkan adanya fluktuasi antarperiode, sehingga tingkat polusi tidak selalu stabil dari bulan ke bulan.  
    3. Kategori kualitas udara yang paling dominan adalah **{top_kategori}**.  
    4. {corr_text}  
    5. Terdapat perbedaan rata-rata PM2.5 antarstasiun pada periode waktu yang dipilih.
    """
)

st.markdown("---")
st.caption("Project Akhir Analisis Kualitas Udara — Felice Yovita")