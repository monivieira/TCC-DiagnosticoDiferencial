import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from scipy.stats import chisquare
import numpy as np
import random
import warnings
try:
    import ipywidgets as widgets
    from IPython.display import display, clear_output, HTML
    HAS_WIDGETS = True
except Exception:
    HAS_WIDGETS = False

# Ignorar avisos para melhorar a visualização
warnings.filterwarnings('ignore')

# Configuração de estilo para visualizações
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("viridis")

# Definição de constantes e valores de referência
# Fonte: Adaptado de valores de referência laboratoriais padrão
# Referências:
# - Sociedade Brasileira de Hematologia e Hemoterapia
# - Manual de Exames Laboratoriais - Fleury Medicina e Saúde
# - Harrison's Principles of Internal Medicine, 20th Edition

# Parâmetros do hemograma a serem considerados
PARAMETROS_HEMOGRAMA = [
    'hemoglobina', 'hematocrito', 'eritrocitos', 'vcm', 'hcm', 'chcm',
    'rdw', 'leucocitos_totais', 'neutrofilos', 'linfocitos', 'monocitos',
    'eosinofilos', 'basofilos', 'plaquetas'
]

# Valores de referência por faixa etária
VALORES_REFERENCIA = {
    'criancas': {  # 0-12 anos
        'hemoglobina': (11.5, 15.5),  # g/dL
        'hematocrito': (35.0, 45.0),  # %
        'eritrocitos': (4.0, 5.2),    # milhões/mm³
        'vcm': (75.0, 87.0),          # fL
        'hcm': (24.0, 30.0),          # pg
        'chcm': (31.0, 37.0),         # g/dL
        'rdw': (11.5, 14.5),          # %
        'leucocitos_totais': (5000, 14500),  # /mm³
        'neutrofilos': (1500, 8000),  # /mm³
        'linfocitos': (1500, 7000),   # /mm³
        'monocitos': (100, 800),      # /mm³
        'eosinofilos': (0, 450),      # /mm³
        'basofilos': (0, 200),        # /mm³
        'plaquetas': (150000, 450000)  # /mm³
    },
    'adultos': {  # 13-59 anos
        'hemoglobina': (12.0, 16.0),  # g/dL
        'hematocrito': (36.0, 46.0),  # %
        'eritrocitos': (4.2, 5.4),    # milhões/mm³
        'vcm': (80.0, 96.0),          # fL
        'hcm': (27.0, 33.0),          # pg
        'chcm': (32.0, 36.0),         # g/dL
        'rdw': (11.5, 14.5),          # %
        'leucocitos_totais': (4000, 10000),  # /mm³
        'neutrofilos': (1800, 7000),  # /mm³
        'linfocitos': (1000, 3000),   # /mm³
        'monocitos': (200, 1000),     # /mm³
        'eosinofilos': (0, 500),      # /mm³
        'basofilos': (0, 100),        # /mm³
        'plaquetas': (150000, 400000)  # /mm³
    },
    'idosos': {  # 60+ anos
        'hemoglobina': (11.5, 15.5),  # g/dL
        'hematocrito': (35.0, 45.0),  # %
        'eritrocitos': (4.0, 5.2),    # milhões/mm³
        'vcm': (80.0, 96.0),          # fL
        'hcm': (27.0, 33.0),          # pg
        'chcm': (32.0, 36.0),         # g/dL
        'rdw': (11.5, 15.0),          # %
        'leucocitos_totais': (4000, 10000),  # /mm³
        'neutrofilos': (1500, 7000),  # /mm³
        'linfocitos': (800, 2500),    # /mm³
        'monocitos': (200, 800),      # /mm³
        'eosinofilos': (0, 500),      # /mm³
        'basofilos': (0, 100),        # /mm³
        'plaquetas': (140000, 380000)  # /mm³
    }
}

# Definição de doenças e seus padrões característicos no hemograma
# Fonte: Literatura médica especializada e livros de hematologia clínica
# Cada doença tem um dicionário com as alterações típicas nos parâmetros
# Os valores são representados como fatores multiplicativos em relação aos valores normais
# Exemplo: 0.7 significa 70% do valor normal (diminuição), 1.5 significa 150% (aumento)

DOENCAS = {
    'Anemia Ferropriva': {
        'descricao': 'Deficiência de ferro levando à diminuição da produção de hemoglobina',
        'alteracoes': {
            'hemoglobina': (0.6, 0.8),  # Diminuição significativa
            'hematocrito': (0.7, 0.85),  # Diminuição moderada
            'vcm': (0.7, 0.9),  # Microcitose
            'hcm': (0.6, 0.8),  # Hipocromia
            'rdw': (1.2, 1.5),  # Aumento (anisocitose)
            'plaquetas': (1.0, 1.3)  # Normal ou levemente aumentado
        },
        'prevalencia': 0.08  # 8% da população
    },
    'Anemia Megaloblástica': {
        'descricao': 'Deficiência de vitamina B12 ou ácido fólico causando eritrócitos grandes',
        'alteracoes': {
            'hemoglobina': (0.7, 0.9),  # Diminuição
            'hematocrito': (0.7, 0.9),  # Diminuição
            'vcm': (1.1, 1.4),  # Macrocitose
            'leucocitos_totais': (0.7, 0.9),  # Leucopenia leve
            'plaquetas': (0.7, 0.9)  # Trombocitopenia leve
        },
        'prevalencia': 0.02  # 2% da população
    },
    'Leucemia Mieloide Aguda': {
        'descricao': 'Câncer que afeta as células mieloides na medula óssea',
        'alteracoes': {
            'hemoglobina': (0.5, 0.8),  # Anemia
            'leucocitos_totais': (1.5, 50.0),  # Leucocitose extrema
            'neutrofilos': (0.2, 0.6),  # Neutropenia relativa
            'plaquetas': (0.2, 0.6)  # Trombocitopenia
        },
        'prevalencia': 0.0004  # 0.04% da população
    },
    'Leucemia Linfocítica Crônica': {
        'descricao': 'Câncer que afeta os linfócitos B, progredindo lentamente',
        'alteracoes': {
            'leucocitos_totais': (1.5, 10.0),  # Leucocitose
            'linfocitos': (3.0, 20.0),  # Linfocitose extrema
            'plaquetas': (0.7, 1.0)  # Normal ou diminuído
        },
        'prevalencia': 0.0006  # 0.06% da população
    },
    'Policitemia Vera': {
        'descricao': 'Produção excessiva de células sanguíneas pela medula óssea',
        'alteracoes': {
            'hemoglobina': (1.2, 1.4),  # Aumento
            'hematocrito': (1.2, 1.5),  # Aumento significativo
            'eritrocitos': (1.2, 1.5),  # Eritrocitose
            'leucocitos_totais': (1.2, 2.0),  # Leucocitose
            'plaquetas': (1.2, 2.0)  # Trombocitose
        },
        'prevalencia': 0.0002  # 0.02% da população
    },
    'Trombocitopenia Imune': {
        'descricao': 'Destruição de plaquetas mediada pelo sistema imunológico',
        'alteracoes': {
            'plaquetas': (0.05, 0.3)  # Trombocitopenia severa
        },
        'prevalencia': 0.001  # 0.1% da população
    },
    'Trombocitose Reativa': {
        'descricao': 'Aumento de plaquetas secundário a infecção, inflamação ou deficiência de ferro',
        'alteracoes': {
            'plaquetas': (1.5, 3.0)  # Trombocitose
        },
        'prevalencia': 0.005  # 0.5% da população
    },
    'Anemia Hemolítica': {
        'descricao': 'Destruição prematura dos glóbulos vermelhos',
        'alteracoes': {
            'hemoglobina': (0.6, 0.8),  # Diminuição
            'hematocrito': (0.6, 0.8),  # Diminuição
            'eritrocitos': (0.6, 0.8),  # Diminuição
            'rdw': (1.2, 1.5)  # Aumento (anisocitose)
        },
        'prevalencia': 0.002  # 0.2% da população
    },
    'Infecção Bacteriana': {
        'descricao': 'Resposta a infecção por bactérias',
        'alteracoes': {
            'leucocitos_totais': (1.5, 3.0),  # Leucocitose
            'neutrofilos': (1.5, 3.0),  # Neutrofilia
            'plaquetas': (1.0, 1.5)  # Normal ou aumentado
        },
        'prevalencia': 0.05  # 5% da população
    },
    'Infecção Viral': {
        'descricao': 'Resposta a infecção por vírus',
        'alteracoes': {
            'leucocitos_totais': (0.7, 1.1),  # Normal ou diminuído
            'linfocitos': (1.2, 2.0),  # Linfocitose
            'neutrofilos': (0.7, 1.0),  # Normal ou diminuído
            'plaquetas': (0.7, 1.0)  # Normal ou diminuído
        },
        'prevalencia': 0.1  # 10% da população
    },
    'Parasitose': {
        'descricao': 'Infecção por parasitas',
        'alteracoes': {
            'eosinofilos': (2.0, 10.0),  # Eosinofilia
            'leucocitos_totais': (1.0, 1.5)  # Normal ou aumentado
        },
        'prevalencia': 0.03  # 3% da população
    },
    'Reação Alérgica': {
        'descricao': 'Resposta imunológica a alérgenos',
        'alteracoes': {
            'eosinofilos': (1.5, 5.0),  # Eosinofilia
            'basofilos': (1.0, 2.0)  # Normal ou aumentado
        },
        'prevalencia': 0.15  # 15% da população
    },
    'Mieloma Múltiplo': {
        'descricao': 'Câncer de células plasmáticas na medula óssea',
        'alteracoes': {
            'hemoglobina': (0.6, 0.8),  # Anemia
            'leucocitos_totais': (0.7, 1.0),  # Normal ou diminuído
            'plaquetas': (0.7, 1.0)  # Normal ou diminuído
        },
        'prevalencia': 0.0007  # 0.07% da população
    },
    'Linfoma': {
        'descricao': 'Câncer do sistema linfático',
        'alteracoes': {
            'leucocitos_totais': (0.7, 1.5),  # Variável
            'linfocitos': (0.5, 3.0),  # Variável
            'hemoglobina': (0.7, 0.9)  # Anemia leve
        },
        'prevalencia': 0.002  # 0.2% da população
    },
    'Doença Renal Crônica': {
        'descricao': 'Perda gradual da função renal',
        'alteracoes': {
            'hemoglobina': (0.7, 0.9),  # Anemia
            'hematocrito': (0.7, 0.9),  # Diminuição
            'eritrocitos': (0.7, 0.9)  # Diminuição
        },
        'prevalencia': 0.07  # 7% da população
    },
    'Cirrose Hepática': {
        'descricao': 'Cicatrização do fígado que prejudica sua função',
        'alteracoes': {
            'plaquetas': (0.5, 0.8),  # Trombocitopenia
            'leucocitos_totais': (0.7, 1.0),  # Normal ou diminuído
            'hemoglobina': (0.8, 1.0)  # Normal ou diminuído
        },
        'prevalencia': 0.01  # 1% da população
    },
    'Sepse': {
        'descricao': 'Resposta inflamatória sistêmica grave a uma infecção',
        'alteracoes': {
            'leucocitos_totais': (1.5, 4.0),  # Leucocitose extrema
            'neutrofilos': (1.5, 4.0),  # Neutrofilia
            'plaquetas': (0.5, 0.8)  # Trombocitopenia
        },
        'prevalencia': 0.002  # 0.2% da população
    },
    'Anemia de Doença Crônica': {
        'descricao': 'Anemia associada a doenças inflamatórias crônicas',
        'alteracoes': {
            'hemoglobina': (0.7, 0.9),  # Diminuição moderada
            'hematocrito': (0.7, 0.9),  # Diminuição moderada
            'vcm': (0.9, 1.0),  # Normal ou levemente diminuído
            'ferro': (0.5, 0.8)  # Diminuído
        },
        'prevalencia': 0.05  # 5% da população
    },
    'Talassemia': {
        'descricao': 'Distúrbio genético que afeta a produção de hemoglobina',
        'alteracoes': {
            'hemoglobina': (0.7, 0.9),  # Diminuição
            'hematocrito': (0.7, 0.9),  # Diminuição
            'vcm': (0.6, 0.8),  # Microcitose
            'rdw': (1.1, 1.3)  # Aumento leve
        },
        'prevalencia': 0.004  # 0.4% da população
    },
    'Neutropenia': {
        'descricao': 'Diminuição do número de neutrófilos',
        'alteracoes': {
            'neutrofilos': (0.2, 0.5),  # Diminuição significativa
            'leucocitos_totais': (0.6, 0.9)  # Diminuição
        },
        'prevalencia': 0.002  # 0.2% da população
    }
    ,
    'Dengue': {
        'descricao': 'Infecção viral com hemoconcentração, leucopenia e trombocitopenia',
        'alteracoes': {
            'hematocrito': (1.1, 1.3),
            'hemoglobina': (1.05, 1.2),
            'leucocitos_totais': (0.5, 0.9),
            'neutrofilos': (0.5, 0.9),
            'linfocitos': (1.2, 2.0),
            'plaquetas': (0.2, 0.6)
        },
        'prevalencia': 0.01
    },
    'Pneumonia Bacteriana': {
        'descricao': 'Infecção pulmonar bacteriana com leucocitose e neutrofilia',
        'alteracoes': {
            'leucocitos_totais': (1.5, 3.0),
            'neutrofilos': (1.5, 3.0),
            'plaquetas': (1.1, 1.6)
        },
        'prevalencia': 0.02
    },
    'COVID-19': {
        'descricao': 'Infecção por SARS-CoV-2 com linfopenia e neutrofilia variável',
        'alteracoes': {
            'leucocitos_totais': (0.8, 1.2),
            'linfocitos': (0.5, 0.9),
            'neutrofilos': (1.1, 2.0),
            'plaquetas': (0.8, 1.1)
        },
        'prevalencia': 0.015
    },
    'Hipotireoidismo': {
        'descricao': 'Distúrbio metabólico associado a anemia leve',
        'alteracoes': {
            'hemoglobina': (0.85, 0.95),
            'hematocrito': (0.85, 0.95)
        },
        'prevalencia': 0.03
    },
    'Hipertireoidismo': {
        'descricao': 'Aumento do metabolismo, alterações leves hematológicas',
        'alteracoes': {
            'hemoglobina': (0.9, 0.98),
            'leucocitos_totais': (1.1, 1.3),
            'neutrofilos': (1.1, 1.4),
            'plaquetas': (1.0, 1.2)
        },
        'prevalencia': 0.01
    },
    'Tuberculose': {
        'descricao': 'Infecção crônica com anemia e linfocitose',
        'alteracoes': {
            'hemoglobina': (0.8, 0.95),
            'hematocrito': (0.8, 0.95),
            'linfocitos': (1.1, 1.8),
            'leucocitos_totais': (0.9, 1.2),
            'plaquetas': (1.0, 1.3)
        },
        'prevalencia': 0.005
    },
    'Gastroenterite Viral': {
        'descricao': 'Quadro viral com leucócitos baixos e linfocitose',
        'alteracoes': {
            'leucocitos_totais': (0.7, 1.0),
            'linfocitos': (1.2, 2.0),
            'neutrofilos': (0.7, 1.0),
            'plaquetas': (0.9, 1.1)
        },
        'prevalencia': 0.02
    },
    'Sinusite Bacteriana': {
        'descricao': 'Infecção das vias aéreas superiores com neutrofilia',
        'alteracoes': {
            'leucocitos_totais': (1.2, 2.0),
            'neutrofilos': (1.2, 2.0),
            'plaquetas': (1.0, 1.3)
        },
        'prevalencia': 0.02
    },
    'Infecção Urinária': {
        'descricao': 'Infecção de trato urinário com leucocitose',
        'alteracoes': {
            'leucocitos_totais': (1.2, 2.0),
            'neutrofilos': (1.2, 2.0),
            'plaquetas': (1.0, 1.3)
        },
        'prevalencia': 0.02
    },
    'Bronquite Aguda': {
        'descricao': 'Inflamação brônquica com neutrofilia leve',
        'alteracoes': {
            'leucocitos_totais': (1.0, 1.5),
            'neutrofilos': (1.1, 1.8),
            'linfocitos': (0.9, 1.1)
        },
        'prevalencia': 0.015
    },
    'Otite Média Aguda': {
        'descricao': 'Infecção do ouvido médio com leucocitose',
        'alteracoes': {
            'leucocitos_totais': (1.2, 2.0),
            'neutrofilos': (1.2, 2.0)
        },
        'prevalencia': 0.015
    }
}

def gerar_idade():
    """
    Gera uma idade aleatória com distribuição realista.

    Returns:
        int: Idade gerada
    """
    # Distribuição de idades na população
    grupos = [
        (0, 12, 0.2),    # Crianças: 20%
        (13, 59, 0.6),   # Adultos: 60%
        (60, 90, 0.2)    # Idosos: 20%
    ]

    grupo = random.choices([0, 1, 2], weights=[g[2] for g in grupos], k=1)[0]
    min_idade, max_idade, _ = grupos[grupo]

    return random.randint(min_idade, max_idade)

def determinar_faixa_etaria(idade):
    """
    Determina a faixa etária com base na idade.

    Args:
        idade (int): Idade em anos

    Returns:
        str: Faixa etária ('criancas', 'adultos' ou 'idosos')
    """
    if idade <= 12:
        return 'criancas'
    elif idade <= 59:
        return 'adultos'
    else:
        return 'idosos'

def gerar_valor_normal(parametro, faixa_etaria):
    """
    Gera um valor normal para um parâmetro do hemograma de acordo com a faixa etária.

    Args:
        parametro (str): Nome do parâmetro
        faixa_etaria (str): Faixa etária ('criancas', 'adultos' ou 'idosos')

    Returns:
        float: Valor gerado dentro da faixa de normalidade
    """
    min_val, max_val = VALORES_REFERENCIA[faixa_etaria][parametro]

    # Distribuição normal truncada dentro dos limites de referência
    media = (min_val + max_val) / 2
    desvio = (max_val - min_val) / 6  # 99.7% dos valores dentro dos limites

    valor = np.random.normal(media, desvio)
    return max(min_val, min(max_val, valor))  # Truncar nos limites

def aplicar_alteracoes_doenca(valores_normais, doenca):
    """
    Aplica as alterações características de uma doença aos valores normais.

    Args:
        valores_normais (dict): Dicionário com valores normais
        doenca (str): Nome da doença

    Returns:
        dict: Valores alterados de acordo com o padrão da doença
    """
    valores_alterados = valores_normais.copy()

    # Aplica as alterações específicas da doença
    for parametro, (fator_min, fator_max) in DOENCAS[doenca]['alteracoes'].items():
        if parametro in valores_normais:
            # Escolhe um fator aleatório dentro do intervalo de alteração
            fator = random.uniform(fator_min, fator_max)
            valores_alterados[parametro] *= fator

    return valores_alterados

def gerar_banco_hemogramas(n_registros=1000):
    """
    Gera um banco de dados de hemogramas com valores normais e alterados.

    Args:
        n_registros (int): Número de registros a serem gerados

    Returns:
        pandas.DataFrame: DataFrame com os registros gerados
    """
    registros = []

    # Lista de doenças com suas prevalências
    doencas_lista = list(DOENCAS.keys())
    prevalencias = [DOENCAS[d]['prevalencia'] for d in doencas_lista]

    # Normaliza as prevalências para soma = 0.3 (30% dos registros terão alguma doença)
    soma_prevalencias = sum(prevalencias)
    prevalencias = [p * 0.3 / soma_prevalencias for p in prevalencias]

    # Adiciona a opção "Sem doença" com 70% de probabilidade
    doencas_lista.append("Sem doença")
    prevalencias.append(0.7)

    for i in range(n_registros):
        # Gera idade e determina faixa etária
        idade = gerar_idade()
        faixa_etaria = determinar_faixa_etaria(idade)

        # Gera valores normais para todos os parâmetros
        valores_normais = {}
        for parametro in PARAMETROS_HEMOGRAMA:
            if parametro in VALORES_REFERENCIA[faixa_etaria]:
                valores_normais[parametro] = gerar_valor_normal(parametro, faixa_etaria)

        # Escolhe uma doença (ou "Sem doença") com base nas prevalências
        doenca = random.choices(doencas_lista, weights=prevalencias, k=1)[0]

        # Se for uma doença, aplica as alterações características
        if doenca != "Sem doença":
            valores_finais = aplicar_alteracoes_doenca(valores_normais, doenca)
        else:
            valores_finais = valores_normais

        # Cria o registro
        registro = {
            'id': i + 1,
            'idade': idade,
            'faixa_etaria': faixa_etaria,
            'doenca': doenca
        }

        # Adiciona os valores dos parâmetros
        for parametro, valor in valores_finais.items():
            registro[parametro] = valor

        registros.append(registro)

    # Cria o DataFrame
    df = pd.DataFrame(registros)

    return df

def gerar_banco_por_incidencia(n_total=75000, sem_doenca_share=0.6):
    registros = []
    i = 1
    pesos = {d: DOENCAS[d].get('prevalencia', 0.001) for d in DOENCAS}
    soma = sum(pesos.values()) or 1.0
    doenca_share_total = max(0.0, 1.0 - float(sem_doenca_share))
    probs_doencas = {d: (w / soma) * doenca_share_total for d, w in pesos.items()}
    doencas_lista = list(probs_doencas.keys()) + ['Sem doença']
    probabilidades = [probs_doencas[d] for d in probs_doencas] + [sem_doenca_share]

    for _ in range(n_total):
        escolha = random.choices(doencas_lista, weights=probabilidades, k=1)[0]
        idade = gerar_idade()
        faixa_etaria = determinar_faixa_etaria(idade)
        valores_normais = {}
        for parametro in PARAMETROS_HEMOGRAMA:
            if parametro in VALORES_REFERENCIA[faixa_etaria]:
                valores_normais[parametro] = gerar_valor_normal(parametro, faixa_etaria)
        if escolha != 'Sem doença':
            valores_finais = aplicar_alteracoes_doenca(valores_normais, escolha)
        else:
            valores_finais = valores_normais
        registro = {
            'id': i,
            'idade': idade,
            'faixa_etaria': faixa_etaria,
            'doenca': escolha
        }
        for parametro, valor in valores_finais.items():
            registro[parametro] = valor
        registros.append(registro)
        i += 1
    df = pd.DataFrame(registros)
    return df

def validar_distribuicao(df, sem_doenca_share=0.6):
    pesos = {d: DOENCAS[d].get('prevalencia', 0.001) for d in DOENCAS}
    soma = sum(pesos.values()) or 1.0
    doenca_share_total = max(0.0, 1.0 - float(sem_doenca_share))
    esperadas = {d: (w / soma) * doenca_share_total for d, w in pesos.items()}
    esperadas['Sem doença'] = sem_doenca_share

    obs_counts = df['doenca'].value_counts().to_dict()
    todas = list(esperadas.keys())
    obs = [obs_counts.get(k, 0) for k in todas]
    exp = [esperadas[k] * len(df) for k in todas]
    stat, p = chisquare(obs, f_exp=exp)
    return {
        'esperadas_proporcao': esperadas,
        'observadas_contagem': obs_counts,
        'qui_quadrado': stat,
        'p_valor': p
    }

def obter_minimo_referencia(parametro, faixa):
    ref = VALORES_REFERENCIA.get(faixa, {}).get(parametro)
    if ref is None:
        return 0.001
    return float(ref[0])

def corrigir_registros(df):
    df = df.copy()
    contagens = {}
    por_doenca = {}
    inteiros = {"leucocitos_totais", "neutrofilos", "linfocitos", "monocitos", "eosinofilos", "basofilos", "plaquetas"}
    for parametro in PARAMETROS_HEMOGRAMA:
        mins = df.apply(lambda r: obter_minimo_referencia(parametro, r.get("faixa_etaria")), axis=1)
        mask = df[parametro].isna() | (df[parametro] <= 0)
        if parametro in inteiros:
            valores = np.maximum(1, np.where(mins > 0, mins.astype(int), 1))
        else:
            valores = np.maximum(mins * 0.85, 0.001)
        if mask.any():
            df.loc[mask, parametro] = valores[mask]
            contagens[parametro] = int(mask.sum())
            dcounts = df.loc[mask, "doenca"].value_counts().to_dict()
            por_doenca[parametro] = dcounts
        else:
            contagens[parametro] = 0
            por_doenca[parametro] = {}
    return df, {"corrigidos_por_parametro": contagens, "corrigidos_por_doenca": por_doenca}

def validar_integridade(df):
    zeros_por_param = {}
    nans_por_param = {}
    for parametro in PARAMETROS_HEMOGRAMA:
        zeros_por_param[parametro] = int((df[parametro] <= 0).sum())
        nans_por_param[parametro] = int(df[parametro].isna().sum())
    return {"zeros": zeros_por_param, "nans": nans_por_param}

def treinar_modelo(df):
    """
    Treina um modelo de classificação para diagnóstico diferencial.

    Args:
        df (pandas.DataFrame): DataFrame com os registros de hemogramas

    Returns:
        tuple: Modelo treinado, acurácia, relatório de classificação
    """
    # Prepara os dados
    X = df[PARAMETROS_HEMOGRAMA]
    y = df['doenca']

    # Divide em conjuntos de treino e teste
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Treina o modelo
    modelo = RandomForestClassifier(n_estimators=100, random_state=42)
    modelo.fit(X_train, y_train)

    # Avalia o modelo
    y_pred = modelo.predict(X_test)
    acuracia = accuracy_score(y_test, y_pred)
    relatorio = classification_report(y_test, y_pred)

    return modelo, acuracia, relatorio, X_test, y_test

def calcular_probabilidades(modelo, valores_hemograma):
    """
    Calcula as probabilidades para cada doença com base nos valores do hemograma.

    Args:
        modelo: Modelo treinado
        valores_hemograma (dict): Valores do hemograma

    Returns:
        dict: Dicionário com as probabilidades para cada doença
    """
    # Converte os valores para um DataFrame
    df_valores = pd.DataFrame([valores_hemograma])

    # Seleciona apenas os parâmetros usados pelo modelo
    df_valores = df_valores[PARAMETROS_HEMOGRAMA]

    # Calcula as probabilidades
    probabilidades = modelo.predict_proba(df_valores)[0]

    # Cria um dicionário com as doenças e suas probabilidades
    resultado = {}
    for i, doenca in enumerate(modelo.classes_):
        resultado[doenca] = probabilidades[i] * 100  # Converte para percentual

    # Ordena por probabilidade decrescente
    resultado = {k: v for k, v in sorted(resultado.items(), key=lambda item: item[1], reverse=True)}

    return resultado

def criar_interface_usuario(modelo):
    """
    Cria uma interface de usuário para entrada de dados e visualização de resultados.

    Args:
        modelo: Modelo treinado
    """
    # Cria widgets para entrada de dados
    idade_widget = widgets.IntSlider(value=30, min=0, max=100, step=1, description='Idade:')

    # Definição das unidades e descrições para cada parâmetro
    unidades = {
        'hemoglobina': ' g/dL',
        'hematocrito': ' %',
        'eritrocitos': ' milhões/mm³',
        'vcm': ' fL',
        'hcm': ' pg',
        'chcm': ' g/dL',
        'rdw': ' %',
        'leucocitos_totais': ' /mm³',
        'neutrofilos': ' /mm³',
        'linfocitos': ' /mm³',
        'monocitos': ' /mm³',
        'eosinofilos': ' /mm³',
        'basofilos': ' /mm³',
        'plaquetas': ' /mm³'
    }

    parametros_widgets = {}
    for parametro in PARAMETROS_HEMOGRAMA:
        # Define valores mínimos e máximos com base nos valores de referência
        min_val = min([VALORES_REFERENCIA[faixa][parametro][0] for faixa in VALORES_REFERENCIA if parametro in VALORES_REFERENCIA[faixa]])
        max_val = max([VALORES_REFERENCIA[faixa][parametro][1] for faixa in VALORES_REFERENCIA if parametro in VALORES_REFERENCIA[faixa]])

        # Ajusta os limites para permitir valores anormais
        min_val *= 0.5
        max_val *= 2.0

        # Cria o widget com descrição incluindo a unidade
        descricao = f'{parametro.capitalize()}{unidades[parametro]}:'

        # Cria o widget
        if parametro in ['leucocitos_totais', 'neutrofilos', 'linfocitos', 'monocitos', 'eosinofilos', 'basofilos', 'plaquetas']:
            # Para valores grandes, usa TextBox em vez de IntSlider
            parametros_widgets[parametro] = widgets.Text(
                value='',
                placeholder=f'Ex: {int(min_val + (max_val - min_val) / 2)}',
                description=descricao,
                style={'description_width': 'auto'}
            )
        else:
            # Para valores pequenos, usa TextBox em vez de FloatSlider
            parametros_widgets[parametro] = widgets.Text(
                value='',
                placeholder=f'Ex: {(min_val + (max_val - min_val) / 2):.2f}'.replace('.', '.'),
                description=descricao,
                style={'description_width': 'auto'}
            )

    # Botão para análise
    botao_analisar = widgets.Button(description='Analisar Hemograma')
    saida = widgets.Output()

    # Função para análise
    def analisar_hemograma(b):
        with saida:
            clear_output()

            # Coleta os valores dos widgets
            idade = idade_widget.value
            faixa_etaria = determinar_faixa_etaria(idade)

            valores_hemograma = {}
            erro_entrada = False

            # Instruções para o usuário
            print("Processando valores do hemograma...")

            for parametro, widget in parametros_widgets.items():
                try:
                    # Substitui vírgula por ponto para garantir formato numérico correto
                    valor_texto = widget.value.replace(',', '.')

                    # Verifica se o campo está vazio
                    if not valor_texto.strip():
                        print(f"ERRO: O valor para {parametro} não foi preenchido. Por favor, insira um valor.")
                        erro_entrada = True
                        continue

                    # Converte para float ou int dependendo do parâmetro
                    if parametro in ['leucocitos_totais', 'neutrofilos', 'linfocitos', 'monocitos', 'eosinofilos', 'basofilos', 'plaquetas']:
                        valores_hemograma[parametro] = int(float(valor_texto))
                    else:
                        valores_hemograma[parametro] = float(valor_texto)

                except ValueError:
                    print(f"ERRO: O valor '{widget.value}' para {parametro} não é um número válido. Use ponto como separador decimal.")
                    erro_entrada = True

            # Se houver erro de entrada, não prossegue com a análise
            if erro_entrada:
                print("\nPor favor, corrija os erros acima e tente novamente.")
                return

            # Calcula as probabilidades
            probabilidades = calcular_probabilidades(modelo, valores_hemograma)

            # Exibe os resultados
            print(f"Análise de Hemograma - Paciente de {idade} anos ({faixa_etaria})")
            print("\nValores inseridos:")
            for parametro, valor in valores_hemograma.items():
                min_val, max_val = VALORES_REFERENCIA[faixa_etaria].get(parametro, (0, 0))
                status = "NORMAL" if min_val <= valor <= max_val else "ALTERADO"
                print(f"- {parametro.capitalize()}: {valor:.2f} ({status})")

            print("\nDiagnósticos Diferenciais (Probabilidades):")
            for doenca, prob in probabilidades.items():
                if prob >= 1.0:  # Exibe apenas probabilidades relevantes (>= 1%)
                    if doenca != "Sem doença":
                        descricao = DOENCAS[doenca]['descricao']
                        print(f"- {doenca}: {prob:.2f}% - {descricao}")
                    else:
                        print(f"- {doenca}: {prob:.2f}%")

            # Visualiza os resultados
            plt.figure(figsize=(10, 6))

            # Filtra apenas as doenças com probabilidade >= 1%
            doencas_filtradas = {k: v for k, v in probabilidades.items() if v >= 1.0}

            # Gráfico de barras
            plt.bar(doencas_filtradas.keys(), doencas_filtradas.values())
            plt.xlabel('Diagnóstico')
            plt.ylabel('Probabilidade (%)')
            plt.title('Probabilidades de Diagnósticos Diferenciais')
            plt.xticks(rotation=45, ha='right')
            plt.tight_layout()
            plt.show()

    # Conecta o botão à função
    botao_analisar.on_click(analisar_hemograma)

    # Organiza os widgets
    parametros_box = widgets.VBox([widgets.Label(value="Parâmetros do Hemograma:")] +
                                 [parametros_widgets[p] for p in PARAMETROS_HEMOGRAMA])

    # Exibe a interface
    display(widgets.VBox([
        widgets.HTML(value="<h2>Sistema de Diagnósticos Diferenciais Baseados em Hemogramas</h2>"),
        widgets.HTML(value="""
        <div style="background-color: #f8f9fa; padding: 10px; border-radius: 5px; margin-bottom: 15px;">
            <h4 style="margin-top: 0;">Instruções de Uso:</h4>
            <ul>
                <li>Preencha todos os campos com os valores do hemograma do paciente</li>
                <li>Use ponto (.) como separador decimal (exemplo: 14.5)</li>
                <li>Respeite as unidades de medida indicadas em cada campo</li>
                <li>Após preencher todos os campos, clique em "Analisar Hemograma"</li>
            </ul>
        </div>
        """),
        widgets.HTML(value="<h3>Dados do Paciente</h3>"),
        idade_widget,
        widgets.HTML(value="<h3>Valores do Hemograma</h3>"),
        parametros_box,
        botao_analisar,
        saida
    ]))

def visualizar_distribuicao_doencas(df):
    """
    Visualiza a distribuição de doenças no banco de dados.

    Args:
        df (pandas.DataFrame): DataFrame com os registros de hemogramas
    """
    plt.figure(figsize=(12, 6))

    # Conta a frequência de cada doença
    contagem = df['doenca'].value_counts()

    # Gráfico de barras
    plt.bar(contagem.index, contagem.values)
    plt.xlabel('Doença')
    plt.ylabel('Número de Casos')
    plt.title('Distribuição de Doenças no Banco de Dados')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()

def visualizar_matriz_confusao(y_test, y_pred, classes):
    """
    Visualiza a matriz de confusão do modelo.

    Args:
        y_test: Valores reais
        y_pred: Valores previstos
        classes: Lista de classes
    """
    plt.figure(figsize=(12, 10))

    # Calcula a matriz de confusão
    cm = confusion_matrix(y_test, y_pred, labels=classes)

    # Normaliza a matriz
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    # Visualiza a matriz
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=classes, yticklabels=classes)
    plt.xlabel('Previsão')
    plt.ylabel('Valor Real')
    plt.title('Matriz de Confusão Normalizada')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()

# importância de features removida do sistema

def main():
    import os
    import sys
    import subprocess
    app_path = os.path.join(os.path.dirname(__file__), 'app_streamlit.py')
    subprocess.run([sys.executable, '-m', 'streamlit', 'run', app_path])

if __name__ == "__main__":
    main()
