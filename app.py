import solara
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Configuración visual global para gráficos
sns.set_theme(style="whitegrid")
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["axes.linewidth"] = 0.8

# ==========================================
# 1. CARGA Y PROCESAMIENTO DE DATOS (CACHÉ)
# ==========================================
@solara.memoize
def cargar_datos():
    df = pd.read_csv("nba_dailyleaders_full_24_25.csv")
    df_clean = df.copy()

    # Localía y limpieza de columnas
    if "Unnamed: 3" in df_clean.columns:
        df_clean["Is_Home"] = np.where(df_clean["Unnamed: 3"] == "@", 0, 1)
        df_clean.drop(columns=["Unnamed: 3"], inplace=True)
    else:
        df_clean["Is_Home"] = 1

    # Conversión de minutos (MM:SS -> decimal)
    def convertir_minutos(val):
        if pd.isna(val) or ":" not in str(val):
            return 0.0
        mins, secs = str(val).split(":")
        return float(mins) + float(secs) / 60.0

    df_clean["MP_min"] = df_clean["MP"].apply(convertir_minutos)

    # Limpieza de duplicados, nulos y filtro >= 5 min
    df_clean.drop_duplicates(subset=["Player", "Tm", "Opp", "Date"], inplace=True)
    df_clean[["FG%", "3P%", "FT%"]] = df_clean[["FG%", "3P%", "FT%"]].fillna(0.0)
    df_clean.dropna(subset=["+/-"], inplace=True)
    df_clean = df_clean[df_clean["MP_min"] >= 5.0].copy()

    # Ingeniería de características
    denom_ts = 2 * (df_clean["FGA"] + 0.44 * df_clean["FTA"])
    df_clean["TS%"] = np.where(denom_ts > 0, df_clean["PTS"] / denom_ts, 0.0)
    df_clean["eFG%"] = np.where(
        df_clean["FGA"] > 0,
        (df_clean["FG"] + 0.5 * df_clean["3P"]) / df_clean["FGA"],
        0.0,
    )
    df_clean["STOCKS"] = df_clean["STL"] + df_clean["BLK"]
    df_clean["AST_TOV"] = df_clean["AST"] / (df_clean["TOV"] + 1.0)

    df_clean["Rol_Minutos"] = pd.cut(
        df_clean["MP_min"],
        bins=[5, 18, 30, 60],
        labels=[
            "1. Rotación / Banca (5-18m)",
            "2. Titular / Rol Clave (18-30m)",
            "3. Estrella / Alto Volumen (>30m)",
        ],
        include_lowest=True,
    )

    df_clean["Date"] = pd.to_datetime(df_clean["Date"])
    df_clean["Fase_Temporada"] = np.where(
        df_clean["Date"] >= "2025-04-15", "Play-In / Playoffs", "Temporada Regular"
    )
    df_clean["Condicion"] = np.where(df_clean["Is_Home"] == 1, "Local", "Visitante")
    df_clean["Impacto_Positivo"] = (df_clean["+/-"] > 0).astype(int)
    df_clean["Impacto_Label"] = np.where(
        df_clean["Impacto_Positivo"] == 1, "Positivo (+/- > 0)", "Negativo/Neutro (+/- <= 0)"
    )

    return df_clean


@solara.memoize
def cargar_resultados_modelo():
    return pd.read_csv("resultado_proyecto.csv")


df_base = cargar_datos()
df_modelo = cargar_resultados_modelo()

# ==========================================
# 2. ESTADOS REACTIVOS (FILTROS WEB)
# ==========================================
fase_sel = solara.reactive("Todas")
rol_sel = solara.reactive("Todos")
condicion_sel = solara.reactive("Todas")
equipo_sel = solara.reactive("Todos")

# ==========================================
# 3. INTERFAZ PRINCIPAL DEL DASHBOARD
# ==========================================
@solara.component
def Page():
    solara.Title("NBA 2024/25 | Tablero de Impacto en Cancha")

    equipos_disponibles = ["Todos"] + sorted(df_base["Tm"].dropna().unique().tolist())

    # --- BARRA LATERAL DE FILTROS ---
    with solara.Sidebar():
        solara.Markdown("## 🎛️ Panel de Filtros")
        solara.Markdown("Filtra las actuaciones individuales de la temporada 2024-2025:")

        solara.Select(
            label="Fase de la Temporada",
            value=fase_sel,
            values=["Todas", "Temporada Regular", "Play-In / Playoffs"],
        )
        solara.Select(
            label="Rol según Minutos Jugados",
            value=rol_sel,
            values=[
                "Todos",
                "1. Rotación / Banca (5-18m)",
                "2. Titular / Rol Clave (18-30m)",
                "3. Estrella / Alto Volumen (>30m)",
            ],
        )
        solara.Select(
            label="Localía del Partido",
            value=condicion_sel,
            values=["Todas", "Local", "Visitante"],
        )
        solara.Select(
            label="Equipo (Franquicia)",
            value=equipo_sel,
            values=equipos_disponibles,
        )

        solara.Markdown("---")
        solara.Markdown(
            "**Proyecto Final - Ciencia de Datos**\n\n"
            "Análisis predictivo y exploratorio del impacto neto (`+/- > 0`) en la NBA."
        )

    # --- APLICAR FILTROS ---
    df_f = df_base.copy()
    if fase_sel.value != "Todas":
        df_f = df_f[df_f["Fase_Temporada"] == fase_sel.value]
    if rol_sel.value != "Todos":
        df_f = df_f[df_f["Rol_Minutos"] == rol_sel.value]
    if condicion_sel.value != "Todas":
        df_f = df_f[df_f["Condicion"] == condicion_sel.value]
    if equipo_sel.value != "Todos":
        df_f = df_f[df_f["Tm"] == equipo_sel.value]

    # --- ENCABEZADO ---
    solara.Markdown("# 🏀 Análisis de Rendimiento e Impacto en Cancha — NBA 2024/25")
    solara.Markdown(
        "Evaluación estadística de eficiencia de tiro (**TS%**), creación de juego (**AST**), "
        "control defensivo (**DRB / STOCKS**) y su relación con el impacto positivo en el marcador (**`+/- > 0`**)."
    )

    if len(df_f) == 0:
        solara.Warning("No hay registros que coincidan con la combinación de filtros seleccionada.")
        return

    # --- TARJETAS DE KPIs ---
    total_act = len(df_f)
    pct_pos = df_f["Impacto_Positivo"].mean() * 100
    ts_pos = df_f[df_f["Impacto_Positivo"] == 1]["TS%"].mean() * 100
    ts_neg = df_f[df_f["Impacto_Positivo"] == 0]["TS%"].mean() * 100
    pts_prom = df_f["PTS"].mean()

    with solara.Columns([1, 1, 1, 1]):
        with solara.Card("Actuaciones Filtradas"):
            solara.Markdown(f"## {total_act:,}")
            solara.Markdown(f"Jugadores únicos: **{df_f['Player'].nunique()}**")

        with solara.Card("Tasa Impacto Positivo (+/- > 0)"):
            solara.Markdown(f"## {pct_pos:.1f}%")
            solara.Markdown("Partidos con diferencial neto > 0")

        with solara.Card("TS% con Impacto Positivo"):
            solara.Markdown(f"## {ts_pos:.1f}%")
            solara.Markdown(f"vs. **{ts_neg:.1f}%** cuando `+/- <= 0`")

        with solara.Card("Promedio de Puntos (PTS)"):
            solara.Markdown(f"## {pts_prom:.1f}")
            solara.Markdown(f"Minutos prom.: **{df_f['MP_min'].mean():.1f} min**")

    # --- SECCIÓN 1: ANÁLISIS EXPLORATORIO VISUAL ---
    solara.Markdown("## 📊 1. Análisis Exploratorio: Eficiencia y Participación")

    with solara.Columns([1, 1]):
        # Gráfico 1: Boxplot de TS% según Impacto
        with solara.Card("Distribución de True Shooting % (TS%) por Impacto"):
            fig1, ax1 = plt.subplots(figsize=(6, 4))
            sns.boxplot(
                data=df_f,
                x="Impacto_Label",
                y="TS%",
                hue="Impacto_Label",
                palette={"Negativo/Neutro (+/- <= 0)": "#e74c3c", "Positivo (+/- > 0)": "#2ecc71"},
                legend=False,
                ax=ax1,
            )
            ax1.set_ylim(0, 1.15)
            ax1.set_xlabel("")
            ax1.set_ylabel("True Shooting % (TS%)")
            ax1.set_title("Eficiencia de Tiro según Diferencial en Cancha", fontsize=11, fontweight="bold")
            plt.tight_layout()
            solara.FigureMatplotlib(fig1)
            plt.close(fig1)

        # Gráfico 2: Proporción de Impacto Positivo por Rol de Minutos
        with solara.Card("Tasa de Impacto Positivo por Rol de Minutos"):
            fig2, ax2 = plt.subplots(figsize=(6, 4))
            resumen_rol = (
                df_f.groupby("Rol_Minutos", observed=False)["Impacto_Positivo"]
                .mean()
                .mul(100)
                .reset_index()
            )
            sns.barplot(
                data=resumen_rol,
                x="Rol_Minutos",
                y="Impacto_Positivo",
                hue="Rol_Minutos",
                palette="Blues_d",
                legend=False,
                ax=ax2,
            )
            ax2.set_ylim(0, 75)
            ax2.set_xlabel("")
            ax2.set_ylabel("% Actuaciones con +/- > 0")
            ax2.set_title("Probabilidad de Impacto Positivo según Rol", fontsize=11, fontweight="bold")
            ax2.tick_params(axis="x", rotation=12)
            for p in ax2.patches:
                ax2.annotate(
                    f"{p.get_height():.1f}%",
                    (p.get_x() + p.get_width() / 2.0, p.get_height()),
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="bold",
                )
            plt.tight_layout()
            solara.FigureMatplotlib(fig2)
            plt.close(fig2)

    # --- SECCIÓN 2: RESULTADOS DEL MODELO PREDICTIVO ---
    solara.Markdown("## 🤖 2. Factores Clave según el Modelo Predictivo (Random Forest)")

    with solara.Columns([1.3, 1]):
        with solara.Card("Importancia de Variables (Feature Importance)"):
            fig3, ax3 = plt.subplots(figsize=(7, 3.8))
            df_mod_sorted = df_modelo.sort_values("Importancia_Porcentaje", ascending=True)
            bars = ax3.barh(
                df_mod_sorted["Variable"],
                df_mod_sorted["Importancia_Porcentaje"],
                color="#1f77b4",
            )
            ax3.set_xlim(0, 28)
            ax3.set_xlabel("Importancia Relativa (%)")
            ax3.set_title("Top 6 Variables Predictoras de Impacto Positivo", fontsize=11, fontweight="bold")
            for bar in bars:
                w = bar.get_width()
                ax3.text(w + 0.5, bar.get_y() + bar.get_height() / 2, f"{w:.2f}%", va="center", fontsize=9, fontweight="bold")
            plt.tight_layout()
            solara.FigureMatplotlib(fig3)
            plt.close(fig3)

        with solara.Card("Interpretación Técnica del Modelo"):
            solara.Markdown(
                "El modelo entrenado sobre las actuaciones individuales de la temporada 2024/25 demuestra que:\n\n"
                "1. **La Eficiencia de Tiro (`TS%`)** es el predictor número uno (**23.96%**), superando al volumen bruto de puntos.\n"
                "2. **La Permanencia en Cancha (`MP`)** (**13.69%**) y la **Anotación (`PTS`)** (**11.74%**) consolidan el impacto ofensivo.\n"
                "3. **El Control del Tablero Defensivo (`DRB`, 9.46%)** y la **Creación de Juego (`AST`, 9.35%)** completan el equilibrio necesario para ganar el parcial en cancha."
            )

    # --- SECCIÓN 3: COMPARATIVA ESTADÍSTICA Y TOP ACTUACIONES ---
    solara.Markdown("## 📋 3. Resumen Comparativo y Top Actuaciones Filtradas")

    cols_comp = ["MP_min", "PTS", "TS%", "eFG%", "TRB", "AST", "STOCKS", "TOV", "+/-"]
    tabla_comp = (
        df_f.groupby("Impacto_Label")[cols_comp]
        .mean()
        .round(2)
        .reset_index()
        .rename(columns={"Impacto_Label": "Grupo de Impacto"})
    )

    with solara.Card("Promedios Estadísticos según Impacto en Cancha"):
        solara.DataFrame(tabla_comp)

    cols_top = ["Player", "Tm", "Opp", "Date", "MP_min", "PTS", "TRB", "AST", "TS%", "+/-"]
    top_actuaciones = (
        df_f.sort_values(by=["+/-", "PTS"], ascending=False)[cols_top]
        .head(10)
        .copy()
    )
    top_actuaciones["Date"] = top_actuaciones["Date"].dt.strftime("%Y-%m-%d")
    top_actuaciones["MP_min"] = top_actuaciones["MP_min"].round(1)
    top_actuaciones["TS%"] = (top_actuaciones["TS%"] * 100).round(1)

    with solara.Card("Top 10 Mejores Actuaciones Individuales (según filtros actuales)"):
        solara.DataFrame(top_actuaciones)