
import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.linear_model import LinearRegression
import numpy as np

# Configuración
st.set_page_config(
    page_title="Plataforma Analítica Universitaria",
    layout="wide"
)

# Cargar datos
df = pd.read_csv("tramites_universitarios.csv")

df["fecha"] = pd.to_datetime(df["fecha"])
df["mes"] = df["fecha"].dt.month

# Título
st.title("📊 Plataforma Integral de Analítica Universitaria")
st.subheader("BI + Big Data + IA Ética para la Predicción de Congestión de Trámites")

# Indicadores
c1, c2, c3, c4 = st.columns(4)

c1.metric("Total de Trámites", len(df))
c2.metric("Tiempo Promedio", f"{df['tiempo_atencion'].mean():.1f} días")
c3.metric("Tipos de Trámite", df["tipo_tramite"].nunique())
c4.metric("Áreas", df["area_responsable"].nunique())

st.divider()

# Gráfico 1
st.subheader("Trámites por Tipo")

fig1 = px.bar(
    df["tipo_tramite"].value_counts().reset_index(),
    x="tipo_tramite",
    y="count",
    color="count"
)

st.plotly_chart(fig1, use_container_width=True)

# Gráfico 2
st.subheader("Estado de los Trámites")

fig2 = px.pie(
    df,
    names="estado",
    hole=0.4
)

st.plotly_chart(fig2, use_container_width=True)

# Gráfico 3
st.subheader("Carga de Trabajo por Área")

fig3 = px.bar(
    df["area_responsable"].value_counts().reset_index(),
    x="area_responsable",
    y="count",
    color="count"
)

st.plotly_chart(fig3, use_container_width=True)

# Gráfico 4
tramites_mes = df.groupby("mes").size().reset_index(name="cantidad")

st.subheader("Trámites por Mes")

fig4 = px.line(
    tramites_mes,
    x="mes",
    y="cantidad",
    markers=True
)

st.plotly_chart(fig4, use_container_width=True)

# Predicción
x = np.array(tramites_mes["mes"]).reshape(-1,1)
y = np.array(tramites_mes["cantidad"])

modelo = LinearRegression()
modelo.fit(x,y)

meses = np.arange(1,14).reshape(-1,1)

pred = modelo.predict(meses)

pred_df = pd.DataFrame({
    "mes": meses.flatten(),
    "cantidad": pred
})

st.subheader("Predicción del Próximo Mes")

fig5 = px.line(
    pred_df,
    x="mes",
    y="cantidad",
    markers=True
)

fig5.add_scatter(
    x=tramites_mes["mes"],
    y=tramites_mes["cantidad"],
    mode="lines+markers",
    name="Datos reales"
)

st.plotly_chart(fig5, use_container_width=True)

st.success(f"Predicción para el mes 13: {int(pred[-1])} trámites")
