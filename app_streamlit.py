import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

import index
import io


# Colunas esperadas no CSV (formato exato solicitado)
CSV_COLUMNS = [
    "Age",
    "Gender",
    "Hemoglobin",
    "Platelet_Count",
    "White_Blood_Cells",
    "Red_Blood_Cells",
    "MCV",
    "MCH",
    "MCHC",
]

# Mapeamento CSV -> nomes internos
CSV_TO_INTERNAL = {
    "Age": "idade",
    "Gender": "sexo",
    "Hemoglobin": "hemoglobina",
    "Platelet_Count": "plaquetas",
    "White_Blood_Cells": "leucocitos_totais",
    "Red_Blood_Cells": "eritrocitos",
    "MCV": "vcm",
    "MCH": "hcm",
    "MCHC": "chcm",
}

# Features usadas para treino/inferência (compatível com o CSV)
SELECTED_FEATURES = [
    "hemoglobina",
    "plaquetas",
    "leucocitos_totais",
    "eritrocitos",
    "vcm",
    "hcm",
    "chcm",
]


def treinar_modelo_features(df: pd.DataFrame, features: list[str]):
    X = df[features]
    y = df["doenca"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    modelo = RandomForestClassifier(n_estimators=100, random_state=42)
    modelo.fit(X_train, y_train)
    y_pred = modelo.predict(X_test)
    acuracia = accuracy_score(y_test, y_pred)
    relatorio = classification_report(y_test, y_pred)
    return modelo, acuracia, relatorio


def calcular_probabilidades_features(modelo, valores_hemograma: dict, features: list[str]):
    df_valores = pd.DataFrame([{f: valores_hemograma.get(f, 0) for f in features}])
    probabilidades = modelo.predict_proba(df_valores)[0]
    resultado = {doenca: prob * 100 for doenca, prob in zip(modelo.classes_, probabilidades)}
    resultado = {k: v for k, v in sorted(resultado.items(), key=lambda item: item[1], reverse=True)}
    return resultado

# Cacheia o treinamento para evitar retrain a cada atualização da página
@st.cache_resource
def get_model():
    df = index.gerar_banco_hemogramas(n_registros=1000)
    # Treino usando apenas as features compatíveis com o CSV solicitado
    modelo, acuracia, relatorio = treinar_modelo_features(df, SELECTED_FEATURES)
    return modelo, acuracia, relatorio, df


@st.cache_resource
def get_real_model(file_bytes: bytes):
    df_csv = pd.read_csv(io.BytesIO(file_bytes))

    # Validação: garantir formato exato solicitado
    faltando_csv = [c for c in CSV_COLUMNS if c not in df_csv.columns]
    if faltando_csv:
        raise ValueError("CSV não está no formato solicitado. Faltam colunas: " + ", ".join(faltando_csv))

    # Renomear para nomes internos
    df_real = df_csv.rename(columns=CSV_TO_INTERNAL)

    # Conversões de tipos
    df_real["idade"] = pd.to_numeric(df_real["idade"], errors="coerce").astype("Int64")
    for c in SELECTED_FEATURES:
        df_real[c] = pd.to_numeric(df_real[c], errors="coerce")
    if "sexo" in df_real.columns:
        df_real["sexo"] = df_real["sexo"].astype(str)

    # Se existir coluna 'doenca', treina supervisionado; caso contrário apenas retorna df
    if "doenca" in df_real.columns:
        df_treino = df_real.dropna(subset=SELECTED_FEATURES + ["doenca"])  # remove linhas incompletas
        modelo, acuracia, relatorio = treinar_modelo_features(df_treino, SELECTED_FEATURES)
        return modelo, acuracia, relatorio, df_real
    else:
        return None, None, None, df_real


def construir_inputs_selected():
    valores = {}

    idade = st.number_input("Age", min_value=0, max_value=120, value=30, step=1)
    genero = st.selectbox("Gender", ["Male", "Female"], index=0)

    faixa_etaria = index.determinar_faixa_etaria(int(idade))

    grandes = {"leucocitos_totais", "plaquetas"}
    label_map = {
        "hemoglobina": "Hemoglobin",
        "plaquetas": "Platelet_Count",
        "leucocitos_totais": "White_Blood_Cells",
        "eritrocitos": "Red_Blood_Cells",
        "vcm": "MCV",
        "hcm": "MCH",
        "chcm": "MCHC",
    }

    cols = st.columns(3)
    for i, parametro in enumerate(SELECTED_FEATURES):
        min_val = min(
            [
                index.VALORES_REFERENCIA[faixa][parametro][0]
                for faixa in index.VALORES_REFERENCIA
                if parametro in index.VALORES_REFERENCIA[faixa]
            ]
        )
        max_val = max(
            [
                index.VALORES_REFERENCIA[faixa][parametro][1]
                for faixa in index.VALORES_REFERENCIA
                if parametro in index.VALORES_REFERENCIA[faixa]
            ]
        )
        min_adj = float(min_val) * 0.5
        max_adj = float(max_val) * 2.0
        default = float(min_val + (max_val - min_val) / 2.0)

        rotulo = label_map.get(parametro, parametro.capitalize())
        with cols[i % 3]:
            if parametro in grandes:
                valores[parametro] = st.number_input(
                    rotulo,
                    min_value=int(min_adj),
                    max_value=int(max_adj),
                    value=int(default),
                    step=1,
                    help="Use valores absolutos por mm³ ou conforme indicado.",
                )
            else:
                valores[parametro] = st.number_input(
                    rotulo,
                    min_value=float(min_adj),
                    max_value=float(max_adj),
                    value=float(f"{default:.2f}"),
                    step=0.1,
                    format="%.2f",
                    help="Use ponto como separador decimal.",
                )

    return int(idade), genero, faixa_etaria, valores


def grafico_probabilidades_plotly(df_probs):
    if df_probs.empty:
        st.info("Sem probabilidades após filtros aplicados.")
        return

    fig = px.bar(
        df_probs,
        x="Diagnóstico",
        y="Probabilidade (%)",
        hover_data=["Descrição"],
        color="Probabilidade (%)",
        color_continuous_scale="Viridis",
        title="Probabilidades de Diagnósticos Diferenciais",
    )
    fig.update_layout(
        xaxis_tickangle=-45,
        template="plotly_white",
        margin=dict(l=20, r=20, t=60, b=20),
        height=500,
    )
    st.plotly_chart(fig, use_container_width=True)


def tabela_status(valores, faixa_etaria, idade=None, genero=None):
    linhas = []
    if idade is not None:
        linhas.append({
            "Parâmetro": "Age",
            "Valor": idade,
            "Ref. (min)": None,
            "Ref. (max)": None,
            "Status": "N/D",
        })
    if genero is not None:
        linhas.append({
            "Parâmetro": "Gender",
            "Valor": genero,
            "Ref. (min)": None,
            "Ref. (max)": None,
            "Status": "N/D",
        })
    for parametro, valor in valores.items():
        ref = index.VALORES_REFERENCIA.get(faixa_etaria, {}).get(parametro, (None, None))
        min_ref, max_ref = ref
        if min_ref is None:
            status = "N/D"
        else:
            status = "NORMAL" if min_ref <= valor <= max_ref else "ALTERADO"
        linhas.append({
            "Parâmetro": parametro.capitalize(),
            "Valor": valor,
            "Ref. (min)": min_ref,
            "Ref. (max)": max_ref,
            "Status": status,
        })
    st.subheader("Valores e referência por faixa etária")
    st.dataframe(pd.DataFrame(linhas))


def main():
    st.set_page_config(page_title="Diagnóstico por Hemograma", layout="wide")
    st.title("Sistema de Diagnósticos Diferenciais Baseados em Hemogramas")
    st.markdown(
        """
        Preencha os campos do hemograma e clique em **Analisar Hemograma**.
        Os resultados mostram probabilidades estimadas por um modelo RandomForest
        treinado em um conjunto sintético.
        """
    )

    modelo, acuracia, relatorio, df_sintetico = get_model()

    with st.expander("Sobre o modelo (fictício)"):
        st.write(f"Acurácia (teste sintético): **{acuracia:.2%}**")
        st.text(relatorio)

        st.write("Distribuição de diagnósticos no banco fictício:")
        dist = df_sintetico['doenca'].value_counts().reset_index()
        dist.columns = ["Diagnóstico", "Contagem"]
        st.dataframe(dist, use_container_width=True)

        st.download_button(
            label="Baixar banco fictício (CSV)",
            data=df_sintetico.to_csv(index=False).encode('utf-8'),
            file_name="banco_ficticio.csv",
            mime="text/csv",
        )

    st.sidebar.markdown("### Banco real (CSV)")
    st.sidebar.markdown(
        "Formato esperado (colunas exatas): "
        + ", ".join([f"`{c}`" for c in CSV_COLUMNS])
        + ". Opcionalmente, inclua `doenca` para treinamento supervisionado."
    )
    uploaded = st.sidebar.file_uploader("Enviar CSV real", type=["csv"])
    modelo_real = None
    relatorio_real = None
    acuracia_real = None
    df_real = None
    if uploaded is not None:
        try:
            modelo_real, acuracia_real, relatorio_real, df_real = get_real_model(uploaded.getvalue())
            with st.expander("Sobre o modelo (real / CSV)"):
                if acuracia_real is not None and relatorio_real is not None:
                    st.write(f"Acurácia: **{acuracia_real:.2%}**")
                    st.text(relatorio_real)
                else:
                    st.info("CSV sem coluna `doenca` — sem treinamento supervisionado. O app aceitará os dados para análise e comparação apenas pelas features de entrada.")

                if "doenca" in df_real.columns:
                    dist_real = df_real['doenca'].value_counts().reset_index()
                    dist_real.columns = ["Diagnóstico", "Contagem"]
                    st.dataframe(dist_real, use_container_width=True)
                else:
                    st.write("Colunas no CSV carregado:")
                    st.code(", ".join(df_real.columns))
        except Exception as e:
            st.error(f"Erro ao carregar/treinar com CSV: {e}")

    with st.form("form_hemograma"):
        idade, genero, faixa_etaria, valores = construir_inputs_selected()
        submitted = st.form_submit_button("Analisar Hemograma")

    if submitted:
        tabela_status(valores, faixa_etaria, idade=idade, genero=genero)
        probabilidades = calcular_probabilidades_features(modelo, valores, SELECTED_FEATURES)

        # Monta DataFrame com descrição (quando disponível)
        diag = []
        prob = []
        desc = []
        for k, v in probabilidades.items():
            diag.append(k)
            prob.append(v)
            if k in index.DOENCAS:
                desc.append(index.DOENCAS[k].get("descricao", ""))
            else:
                desc.append("")
        df_probs = pd.DataFrame({
            "Diagnóstico": diag,
            "Probabilidade (%)": prob,
            "Descrição": desc,
        })

        # Controles interativos no sidebar
        st.sidebar.header("Filtros do gráfico")
        min_prob = st.sidebar.slider(
            "Probabilidade mínima (%)",
            min_value=0.0,
            max_value=float(max(df_probs["Probabilidade (%)"])) if not df_probs.empty else 100.0,
            value=1.0,
            step=0.5,
        )
        top_n = st.sidebar.slider(
            "Top N diagnósticos",
            min_value=1,
            max_value=int(len(df_probs)) if len(df_probs) > 0 else 1,
            value=min(10, int(len(df_probs)) if len(df_probs) > 0 else 1),
            step=1,
        )
        order = st.sidebar.radio("Ordenação", ["Descendente", "Ascendente"], index=0)
        incluir_sem_doenca = st.sidebar.checkbox("Incluir 'Sem doença'", value=True)
        termo = st.sidebar.text_input("Buscar diagnóstico")

        df_filt = df_probs.copy()
        if not incluir_sem_doenca:
            df_filt = df_filt[df_filt["Diagnóstico"] != "Sem doença"]
        if termo.strip():
            df_filt = df_filt[df_filt["Diagnóstico"].str.contains(termo, case=False, na=False)]
        df_filt = df_filt[df_filt["Probabilidade (%)"] >= min_prob]
        df_filt = df_filt.sort_values("Probabilidade (%)", ascending=(order == "Ascendente"))
        df_filt = df_filt.head(top_n)

        st.subheader("Diagnósticos Diferenciais (Probabilidades)")
        st.dataframe(df_filt, use_container_width=True)

        grafico_probabilidades_plotly(df_filt)
        st.caption("Dica: passe o mouse para ler a descrição; use a barra lateral para filtrar e ordenar.")

        # Comparação com modelo real (se disponível)
        st.subheader("Comparação: Fictício vs Real (CSV)")
        if modelo_real is None:
            st.info("Envie um CSV com coluna `doenca` para ver a comparação supervisionada.")
        else:
            probs_real = calcular_probabilidades_features(modelo_real, valores, SELECTED_FEATURES)

            # União de diagnósticos de ambos modelos
            all_diags = sorted(set(list(probabilidades.keys())) | set(list(probs_real.keys())))
            linhas = []
            for d in all_diags:
                linhas.append({
                    "Diagnóstico": d,
                    "Fictício (%)": probabilidades.get(d, 0.0),
                    "Real (%)": probs_real.get(d, 0.0),
                    "Descrição": index.DOENCAS.get(d, {}).get("descricao", ""),
                })
            df_comp = pd.DataFrame(linhas)

            # Aplicar filtros semelhantes
            df_comp_filt = df_comp.copy()
            if not incluir_sem_doenca:
                df_comp_filt = df_comp_filt[df_comp_filt["Diagnóstico"] != "Sem doença"]
            if termo.strip():
                df_comp_filt = df_comp_filt[df_comp_filt["Diagnóstico"].str.contains(termo, case=False, na=False)]
            # Filtro pela maior probabilidade entre as duas fontes
            df_comp_filt = df_comp_filt[(df_comp_filt[["Fictício (%)", "Real (%)"]].max(axis=1)) >= min_prob]
            # Ordenação pelo maior valor (fonte escolhida)
            col_sort = "Fictício (%)" if order == "Descendente" else "Real (%)"
            df_comp_filt = df_comp_filt.sort_values(col_sort, ascending=(order == "Ascendente"))
            df_comp_filt = df_comp_filt.head(top_n)

            st.dataframe(df_comp_filt, use_container_width=True)

            # Gráfico de barras agrupadas com Plotly
            df_long = df_comp_filt.melt(
                id_vars=["Diagnóstico", "Descrição"],
                value_vars=["Fictício (%)", "Real (%)"],
                var_name="Fonte",
                value_name="Probabilidade (%)",
            )
            fig = px.bar(
                df_long,
                x="Diagnóstico",
                y="Probabilidade (%)",
                color="Fonte",
                hover_data=["Descrição"],
                barmode="group",
                title="Comparação de Probabilidades: Banco Fictício vs Banco Real",
            )
            fig.update_layout(xaxis_tickangle=-45, template="plotly_white", height=500)
            st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    main()