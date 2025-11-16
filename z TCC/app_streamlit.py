import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
import textwrap
from io import BytesIO
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.decomposition import PCA
import time

import index


# Features usadas para treino/inferência (compatível com o CSV)
SELECTED_FEATURES = [
    "hemoglobina",
    "hematocrito",
    "eritrocitos",
    "vcm",
    "hcm",
    "chcm",
    "plaquetas",
    "leucocitos_totais",
    "neutrofilos",
    "linfocitos",
    "monocitos",
    "eosinofilos",
    "basofilos",
]

LABEL_MAP = {
    "hemoglobina": "Hemoglobina (g/dL)",
    "hematocrito": "Hematócrito (%)",
    "eritrocitos": "Hemácias (milhões/mm³)",
    "vcm": "Volume Corpuscular Médio (VCM, fL)",
    "hcm": "Hemoglobina Corpuscular Média (HCM, pg)",
    "chcm": "CHCM (g/dL)",
    "plaquetas": "Plaquetas (/mm³)",
    "leucocitos_totais": "Leucócitos (/mm³)",
    "neutrofilos": "Segmentados (/mm³)",
    "linfocitos": "Linfócitos (/mm³)",
    "monocitos": "Monócitos (/mm³)",
    "eosinofilos": "Eosinófilos (/mm³)",
    "basofilos": "Basófilos (/mm³)",
}

def get_feature_labels_short(features: list[str]):
    labels = []
    legend = []
    for i, f in enumerate(features, start=1):
        short = LABEL_MAP.get(f)
        if not short:
            short = f"V{i}"
        labels.append(short)
        legend.append({"Abreviação": short, "Nome completo": f})
    return labels, pd.DataFrame(legend)

ABBR_DOENCAS_DEFAULT = {
    "Sem doença": "SD",
    "Anemia Ferropriva": "AF",
    "Anemia Megaloblástica": "AM",
    "Anemia Hemolítica": "AH",
    "Anemia de Doença Crônica": "ADC",
    "Talassemia": "TAL",
    "Leucemia Mieloide Aguda": "LMA",
    "Leucemia Linfocítica Crônica": "LLC",
    "Policitemia Vera": "PV",
    "Trombocitopenia Imune": "PTI",
    "Trombocitose Reativa": "TR",
    "Infecção Bacteriana": "IB",
    "Infecção Viral": "IV",
    "Parasitose": "PAR",
    "Reação Alérgica": "RA",
    "Mieloma Múltiplo": "MM",
    "Linfoma": "LINF",
    "Doença Renal Crônica": "DRC",
    "Cirrose Hepática": "CH",
    "Sepse": "SEP",
    "Dengue": "DENG",
    "Pneumonia Bacteriana": "PB",
    "COVID-19": "COVID",
    "Hipotireoidismo": "HIPO",
    "Hipertireoidismo": "HIPER",
    "Tuberculose": "TB",
    "Gastroenterite Viral": "GV",
    "Sinusite Bacteriana": "SB",
    "Infecção Urinária": "IU",
    "Bronquite Aguda": "BA",
    "Otite Média Aguda": "OMA",
}

def build_diag_abbr(doencas: list[str]):
    legend = []
    used = set()
    mapping = {}
    idx = 1
    for d in doencas:
        abbr = ABBR_DOENCAS_DEFAULT.get(d)
        if not abbr:
            abbr = f"D{idx}"
            idx += 1
        base = abbr
        k = 1
        while abbr in used:
            abbr = f"{base}.{k}"
            k += 1
        used.add(abbr)
        mapping[d] = abbr
        legend.append({"Abreviação": abbr, "Diagnóstico": d})
    return mapping, pd.DataFrame(legend)


def treinar_modelo_features(df: pd.DataFrame, features: list[str]):
    X = df[features]
    y = df["doenca"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    modelo = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced", random_state=42)
    sw = compute_sample_weight("balanced", y_train)
    modelo.fit(X_train, y_train, sample_weight=sw)
    y_pred = modelo.predict(X_test)
    acuracia = accuracy_score(y_test, y_pred)
    relatorio = classification_report(y_test, y_pred)
    return modelo, acuracia, relatorio, X_test, y_test, y_pred


def calcular_probabilidades_features(modelo, valores_hemograma: dict, features: list[str]):
    df_valores = pd.DataFrame([{f: valores_hemograma.get(f, 0) for f in features}])
    probabilidades = modelo.predict_proba(df_valores)[0]
    resultado = {doenca: prob * 100 for doenca, prob in zip(modelo.classes_, probabilidades)}
    resultado = {k: v for k, v in sorted(resultado.items(), key=lambda item: item[1], reverse=True)}
    return resultado

@st.cache_resource
def get_model():
    df = index.gerar_banco_por_incidencia(n_total=75000, sem_doenca_share=0.6)
    df, log_corr = index.corrigir_registros(df)
    val_int = index.validar_integridade(df)
    modelo, acuracia, relatorio, X_test, y_test, y_pred = treinar_modelo_features(df, SELECTED_FEATURES)
    return modelo, acuracia, relatorio, df, X_test, y_test, y_pred, log_corr, val_int


def construir_inputs_selected():
    valores = {}

    idade = st.number_input("Idade", min_value=0, max_value=120, value=30, step=1)
    genero = st.selectbox("Sexo", ["Masculino", "Feminino"], index=0)

    faixa_etaria = index.determinar_faixa_etaria(int(idade))

    grandes = {"leucocitos_totais", "plaquetas", "neutrofilos", "linfocitos", "monocitos", "eosinofilos", "basofilos"}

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

        rotulo = LABEL_MAP.get(parametro, parametro.capitalize())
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

    modelo, acuracia, relatorio, df_sintetico, X_test, y_test, y_pred, log_corr, val_int = get_model()
    if "view" not in st.session_state:
        st.session_state["view"] = None

    st.subheader("Navegação")
    nav_items = [
        ("Análise", "analise"),
        ("Precisão", "metrics"),
        ("Matriz de Confusão", "confusion"),
        ("PCA e Correlação", "pcacorr"),
        ("Importância das Features", "importance"),
        ("Distribuições Auxiliares", "aux"),
    ]
    labels = [lbl for lbl, _ in nav_items]
    keys = [key for _, key in nav_items]
    label_to_key = {lbl: key for lbl, key in nav_items}
    current_label = next((lbl for lbl, key in nav_items if key == st.session_state.get("view")), labels[0])
    selected_label = st.radio(
        "",
        options=labels,
        index=labels.index(current_label),
        horizontal=True,
        key="nav_radio",
    )
    st.session_state["view"] = label_to_key[selected_label]

    if st.session_state["view"] == "analise":
        st.info("Preencha os campos do hemograma e clique em Analisar Hemograma. Os resultados mostram diagnósticos diferenciais sobre o seu hemograma inserido.")
        with st.form("form_hemograma"):
            idade, genero, faixa_etaria, valores = construir_inputs_selected()
            submitted = st.form_submit_button("Analisar Hemograma")
        if submitted:
            tabela_status(valores, faixa_etaria, idade=idade, genero=genero)
            probabilidades = calcular_probabilidades_features(modelo, valores, SELECTED_FEATURES)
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
    elif st.session_state["view"] == "metrics":
        st.info("Esta seção exibe a precisão do modelo, apresentando a acurácia tanto do banco de dados quanto das doenças contidas nele.")
        st.subheader("Métricas do modelo")
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            st.metric(label="Acurácia (teste)", value=f"{acuracia:.2%}")
        with col_m2:
            report_dict = classification_report(y_test, y_pred, output_dict=True)
            df_report = pd.DataFrame(report_dict).T
            df_report = df_report[["precision", "recall", "f1-score", "support"]]
            df_report["precision"] = df_report["precision"].round(3)
            df_report["recall"] = df_report["recall"].round(3)
            df_report["f1-score"] = df_report["f1-score"].round(3)
            st.dataframe(df_report, use_container_width=True)
            fig_prec, ax_prec = plt.subplots(figsize=(10, max(6, len(df_report) * 0.4)))
            ax_prec.axis('off')
            tbl = ax_prec.table(
                cellText=df_report.values,
                rowLabels=df_report.index,
                colLabels=df_report.columns,
                loc='center'
            )
            tbl.auto_set_font_size(False)
            tbl.set_fontsize(8)
            tbl.scale(1, 1.3)
            buf_png = BytesIO()
            fig_prec.savefig(buf_png, format='png', bbox_inches='tight', dpi=200)
            buf_png.seek(0)
            buf_pdf = BytesIO()
            fig_prec.savefig(buf_pdf, format='pdf', bbox_inches='tight')
            buf_pdf.seek(0)
            st.download_button(
                label="Baixar precisão (PNG)",
                data=buf_png.getvalue(),
                file_name="precisao_modelo.png",
                mime="image/png",
            )
            st.download_button(
                label="Baixar precisão (PDF)",
                data=buf_pdf.getvalue(),
                file_name="precisao_modelo.pdf",
                mime="application/pdf",
            )
        with st.expander("Validação da distribuição"):
            val = index.validar_distribuicao(df_sintetico, sem_doenca_share=0.6)
            esperadas = pd.DataFrame({
                'Classe': list(val['esperadas_proporcao'].keys()),
                'Proporção esperada': list(val['esperadas_proporcao'].values())
            }).sort_values('Proporção esperada', ascending=False)
            observadas = pd.DataFrame({
                'Classe': list(val['observadas_contagem'].keys()),
                'Contagem observada': list(val['observadas_contagem'].values())
            }).sort_values('Contagem observada', ascending=False)
            st.write(f"Qui-quadrado: {val['qui_quadrado']:.2f} | p-valor: {val['p_valor']:.4f}")
            st.dataframe(esperadas, use_container_width=True)
            st.dataframe(observadas, use_container_width=True)
        with st.expander("Revisão de integridade dos dados"):
            st.write("Correções aplicadas por parâmetro:")
            st.dataframe(pd.DataFrame({'Parâmetro': list(log_corr['corrigidos_por_parametro'].keys()), 'Registros corrigidos': list(log_corr['corrigidos_por_parametro'].values())}))
            st.write("Zeros e NaNs remanescentes por parâmetro:")
            rem = pd.DataFrame({'Parâmetro': list(val_int['zeros'].keys()), 'Zeros': list(val_int['zeros'].values()), 'NaNs': list(val_int['nans'].values())})
            st.dataframe(rem, use_container_width=True)
    elif st.session_state["view"] == "confusion":
        st.info("Visualize a matriz de confusão do modelo, que mostra o desempenho da classificação para cada doença.")
        st.subheader("Matriz de confusão")
        classes = list(modelo.classes_)
        labels_wrapped = [textwrap.fill(c, width=12) for c in classes]
        cm = confusion_matrix(y_test, y_pred, labels=classes)
        cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
        size = max(12, int(len(classes) * 0.7))
        fig_cm, ax_cm = plt.subplots(figsize=(size, size))
        sns.heatmap(
            cm_norm,
            annot=True,
            fmt=".2f",
            cmap="Blues",
            xticklabels=labels_wrapped,
            yticklabels=labels_wrapped,
            linewidths=0.3,
            cbar_kws={"shrink": 0.6},
            annot_kws={"size": 7},
            ax=ax_cm,
            square=True,
        )
        ax_cm.set_xlabel("Previsão")
        ax_cm.set_ylabel("Valor real")
        ax_cm.tick_params(axis='x', rotation=45, labelsize=8)
        ax_cm.tick_params(axis='y', rotation=0, labelsize=8)
        plt.tight_layout()
        st.pyplot(fig_cm, use_container_width=True)
        buf = BytesIO()
        fig_cm.savefig(buf, format="png", bbox_inches="tight", dpi=200)
        buf.seek(0)
        st.download_button(
            label="Baixar matriz de confusão (PNG)",
            data=buf.getvalue(),
            file_name="matriz_confusao.png",
            mime="image/png",
        )
    elif st.session_state["view"] == "pcacorr":
        st.info("Explore as análises de Componentes Principais (PCA) e correlações entre as features. Esta visualização ajuda a entender a estrutura dos dados.")
        with st.spinner("Carregando correlação..."):
            df_corr = df_sintetico[SELECTED_FEATURES].corr()
            feature_labels_pt, legend_feat = get_feature_labels_short(SELECTED_FEATURES)
            fig_corr = px.imshow(
                df_corr.values,
                x=feature_labels_pt,
                y=feature_labels_pt,
                color_continuous_scale="Viridis",
                text_auto=".2f",
                aspect="equal",
            )
            fig_corr.update_layout(
                template="plotly_white",
                xaxis_tickangle=-45,
                margin=dict(l=20, r=20, t=60, b=60),
                height=max(500, int(len(SELECTED_FEATURES) * 30)),
            )
            st.plotly_chart(fig_corr, use_container_width=True)
            st.caption("Legenda de abreviações (variáveis)")
            st.dataframe(legend_feat, use_container_width=True)
            fig_corr_mpl, ax_corr_mpl = plt.subplots(figsize=(8, 8))
            sns.heatmap(df_corr, annot=True, fmt=".2f", cmap="viridis", ax=ax_corr_mpl, square=True)
            buf_corr = BytesIO()
            fig_corr_mpl.savefig(buf_corr, format="png", bbox_inches="tight", dpi=200)
            buf_corr.seek(0)
            st.download_button(label="Baixar Correlação (PNG)", data=buf_corr.getvalue(), file_name="correlacao.png", mime="image/png")
        with st.spinner("Carregando PCA..."):
            pca = PCA(n_components=2, random_state=42)
            X = df_sintetico[SELECTED_FEATURES].values
            X_pca = pca.fit_transform(X)
            df_pca = pd.DataFrame({"PC1": X_pca[:, 0], "PC2": X_pca[:, 1], "doenca": df_sintetico["doenca"]})
            if len(df_pca) > 5000:
                df_pca = df_pca.sample(5000, random_state=42)
            dist_pca = df_pca['doenca'].value_counts()
            default_opts = list(dist_pca.head(10).index)
            opts = st.sidebar.multiselect("Diagnósticos a mostrar (PCA)", list(dist_pca.index), default=default_opts)
            df_pca_filt = df_pca[df_pca['doenca'].isin(opts)] if opts else df_pca
            fig_pca = px.scatter(df_pca_filt, x="PC1", y="PC2", color="doenca", title="PCA dos dados sintéticos", opacity=0.6, hover_data=["doenca"], render_mode="webgl")
            fig_pca.update_layout(template="plotly_white", legend=dict(font=dict(size=8), orientation="v", y=1.0, x=1.02), margin=dict(l=20, r=200, t=60, b=20))
            st.plotly_chart(fig_pca, use_container_width=True)
            fig_pca_mpl, ax_pca_mpl = plt.subplots(figsize=(8, 8))
            for d, sub in df_pca_filt.groupby("doenca"):
                ax_pca_mpl.scatter(sub["PC1"], sub["PC2"], s=8, label=d, alpha=0.7)
            ax_pca_mpl.legend(loc="best", fontsize=7)
            ax_pca_mpl.set_xlabel("PC1")
            ax_pca_mpl.set_ylabel("PC2")
            buf_pca = BytesIO()
            fig_pca_mpl.savefig(buf_pca, format="png", bbox_inches="tight", dpi=200)
            buf_pca.seek(0)
            st.download_button(label="Baixar PCA (PNG)", data=buf_pca.getvalue(), file_name="pca.png", mime="image/png")
    elif st.session_state["view"] == "importance":
        st.info("Verifique quais features têm maior impacto nas previsões do modelo, classificadas por importância relativa.")
        st.subheader("Importância das Features")
        importancias = modelo.feature_importances_
        ord_idx = np.argsort(importancias)[::-1]
        df_imp = pd.DataFrame({"Feature": [LABEL_MAP.get(SELECTED_FEATURES[i], SELECTED_FEATURES[i]) for i in ord_idx], "Importância": importancias[ord_idx]})
        fig_imp = px.bar(df_imp, x="Feature", y="Importância", title="Importância para o diagnóstico")
        fig_imp.update_layout(xaxis_tickangle=-45, template="plotly_white")
        st.plotly_chart(fig_imp, use_container_width=True)
    elif st.session_state["view"] == "aux":
        st.info("Analise as distribuições estatísticas dos dados para compreender melhor as características do conjunto de dados.")
        st.subheader("Distribuições Auxiliares")
        df_leuk = df_sintetico[["doenca", "leucocitos_totais"]].copy()
        df_leuk_mean = df_leuk.groupby("doenca", as_index=False)["leucocitos_totais"].mean().sort_values("leucocitos_totais", ascending=False)
        fig_leuk = px.bar(df_leuk_mean.head(15), x="doenca", y="leucocitos_totais", title="Leucócitos médios por diagnóstico")
        fig_leuk.update_layout(xaxis_tickangle=-45, template="plotly_white")
        st.plotly_chart(fig_leuk, use_container_width=True)

    

    

    


    with st.expander("Sobre o Modelo"):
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


if __name__ == "__main__":
    main()
