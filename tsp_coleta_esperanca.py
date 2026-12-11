"""
================================================================================
   OTIMIZAÇÃO DE ROTAS DE COLETA SELETIVA EM ESPERANÇA - PB
   Disciplina de Inteligência Artificial — IFPB Campus Esperança
================================================================================

  "Qual é a melhor ordem para o caminhão de reciclagem visitar os 16 pontos
   da cidade, dirigindo o menos possível?"

  Esse é o Problema do Caixeiro Viajante (TSP): sair da garagem, passar em
  cada ponto UMA única vez e voltar para a garagem, com o menor caminho.
  É um problema clássico de BUSCA COMBINATÓRIA da Inteligência Artificial.

  COMO O PROGRAMA RESOLVE (aplica 2 técnicas de IA):

  1) VIZINHO MAIS PRÓXIMO (busca gulosa / baseline)
     -> O motorista sempre vai para o ponto mais próximo do atual.
     -> Rápido, mas ele "não enxerga o futuro": às vezes pula de um bairro
        para o outro e acaba dirigindo mais do que o necessário.

  2) ALGORITMO GENÉTICO (computação evolutiva / metaheurística)
     -> Busca inspirada no princípio da seleção natural, só que com ROTAS:
        · cria 200 rotas aleatórias;
        -> "cruza" as melhores para gerar filhos (crossover OX);
        -> dá uma pequena "mexida" nelas (mutação 2-opt);
        -> mantém sempre as 2 melhores intactas (elitismo);
        -> repete até a rota parar de melhorar.
     -> No final, achou uma rota ~15% mais curta que o método 1.

  O QUE O PROGRAMA GERA AO RODAR:
     · Mostra tudo na tela (em linguagem simples)
     · mapa_rotas_esperanca.html      -> mapa com as 2 rotas (abrir no navegador)
       (sempre salvo dentro desta pasta, independentemente de onde rodar)
       -> no canto superior direito há BOTÕES para alternar a rota exibida:
          [🟢] só a rota do Algoritmo Genético
          [🔴] só a rota do Vizinho Mais Próximo
          [🔄] as duas juntas (para comparar)
          Os marcadores (garagem e pontos) ficam sempre visíveis.

  AUTORIA: Alison Andrade Alves; José Arthur de Araújo Almeida
  Instituto Federal de Educação, Ciência e Tecnologia da Paraíba (IFPB)
  Campus Esperança
================================================================================
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import folium  # para gerar o mapa interativo

# Pasta onde este script está (tsp_esperanca/) - garante que o mapa seja
# salvo sempre aqui, mesmo que o script seja chamado de outra pasta.
DIRETORIO_ATUAL = Path(__file__).resolve().parent


# =============================================================================
# 1. OS 16 PONTOS DE COLETA DA CIDADE
# =============================================================================
# Aqui ficam todos os lugares que o caminhão precisa visitar.
# Cada lugar tem um nome, o bairro e a posição no mapa (latitude/longitude).
#
# IMPORTANTE: o ponto de número 0 é a GARAGEM = onde o caminhão começa e
# termina todo dia. Por isso o índice 0 aparece marcado como "DEPÓSITO".

@dataclass(frozen=True)
class PontoColeta:
    """Um lugar da cidade que o caminhão precisa visitar."""
    nome: str        # ex.: "Mercado Público Municipal"
    bairro: str      # ex.: "Centro"
    latitude: float  # posição norte-sul no mapa
    longitude: float # posição leste-oeste no mapa


PONTOS: List[PontoColeta] = [
    PontoColeta("Garagem Municipal / Sec. de Obras", "Centro",          -7.0235, -35.8612),  # 0 = DEPÓSITO
    PontoColeta("IFPB Campus Esperanca",             "Centro",          -7.0268, -35.8645),  # 1
    PontoColeta("Mercado Publico Municipal",         "Centro",          -7.0245, -35.8598),  # 2
    PontoColeta("Praca da Cultura / Igreja Matriz",  "Centro",          -7.0231, -35.8605),  # 3
    PontoColeta("Hospital Municipal de Esperanca",   "Centro",          -7.0280, -35.8570),  # 4
    PontoColeta("UBS do Bairro Novo",                "Bairro Novo",     -7.0210, -35.8550),  # 5
    PontoColeta("Escola Municipal B. Bela Vista",    "Bela Vista",      -7.0310, -35.8640),  # 6
    PontoColeta("Ponto de Coleta Caixa d'Agua",      "Caixa d'Agua",    -7.0205, -35.8670),  # 7
    PontoColeta("Praca do Bairro Sao Miguel",        "Sao Miguel",      -7.0335, -35.8580),  # 8
    PontoColeta("Ginasio Poliesportivo Municipal",   "Centro",          -7.0295, -35.8695),  # 9
    PontoColeta("Terminal Rodoviario de Esperanca",  "Centro",          -7.0220, -35.8630),  # 10
    PontoColeta("Escola Estadual do Centro",         "Centro",          -7.0240, -35.8585),  # 11
    PontoColeta("PEV Bairro Palmeira",               "Palmeira",        -7.0355, -35.8655),  # 12
    PontoColeta("Cemiterio Municipal",               "Sao Miguel",      -7.0370, -35.8610),  # 13
    PontoColeta("UBS Familiar Bairro Novo",          "Bairro Novo",     -7.0205, -35.8535),  # 14
    PontoColeta("Camara Municipal / Centro Cultural", "Centro",         -7.0255, -35.8625),  # 15
]

DEPOSITO: int = 0  # índice da garagem (sempre volta para ela no final)

RAIO_TERRA_KM: float = 6371.0088  # raio médio da Terra em km (padrão científico)


# =============================================================================
# 2. DISTÂNCIA ENTRE DOIS PONTOS (fórmula de Haversine)
# =============================================================================
# Para saber quantos km existem entre a garagem e o mercado, usamos a
# fórmula de Haversine. Ela calcula a distância "em linha reta" sobre a
# superfície curva da Terra (como uma pipa com a corda esticada).
#
# Em vez de depender do Google Maps (que pode cobrar/exigir internet), a
# gente calcula tudo sozinho, aqui dentro do próprio programa.

def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Distância em KM entre dois pontos do mapa.

    Exemplo: haversine_km(-7.0235, -35.8612, -7.0245, -35.8598) = 0,18 km

    Como funciona (resumido):
      1. Converte os graus para radianos (unidade que o cálculo entende);
      2. Mede o "quanto os pontos se afastam" em latitude e longitude;
      3. Aplica a fórmula de Haversine -> raio da Terra × ângulo.
    """
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    d_phi = np.radians(lat2 - lat1)
    d_lam = np.radians(lon2 - lon1)

    a = np.sin(d_phi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(d_lam / 2.0) ** 2
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
    return float(RAIO_TERRA_KM * c)


def construir_matriz_distancias(pontos: List[PontoColeta]) -> np.ndarray:
    """
    Monta a "tabela de distâncias" de todos contra todos.

    Resultado: uma tabela quadrada 16x16 (em km) onde a célula [linha, coluna]
    diz quantos km há entre o ponto da linha e o ponto da coluna.

        Ex.: tabela[0][2] = distância da Garagem até o Mercado.

    A tabela é calculada de uma vez só (em blocos), o que deixa o programa
    muito mais rápido do que usar uma fórmula dentro de um "laço" (for).
    """
    n = len(pontos)
    lat = np.array([p.latitude for p in pontos], dtype=float)
    lon = np.array([p.longitude for p in pontos], dtype=float)

    # --- Cálculo em "bloco" (vetorizado): compara todos os pares de uma vez ---
    phi = np.radians(lat)[:, None]   # latitudes viram uma coluna
    lam = np.radians(lon)[:, None]   # longitudes viram uma coluna
    d_phi = phi - phi.T              # diferença entre todas as latitudes
    d_lam = lam - lam.T              # diferença entre todas as longitudes

    a = np.sin(d_phi / 2.0) ** 2 + np.cos(phi) * np.cos(phi.T) * np.sin(d_lam / 2.0) ** 2
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
    dist = RAIO_TERRA_KM * c

    np.fill_diagonal(dist, 0.0)  # distância de um ponto até ele mesmo = 0 km

    # Confere se a tabela é simétrica (garagem→mercado = mercado→garagem)
    assert np.allclose(dist, dist.T), "A matriz de distancias deve ser simetrica."
    return dist


def custo_tour(tour: np.ndarray, dist: np.ndarray) -> float:
    """
    Calcula o TAMANHO TOTAL de uma rota fechada (em km).

    Um "tour" é só uma ordem de visita, ex.: [0, 3, 2, 11, ...]
    A função soma as distâncias de cada "pulo" consecutivo e ainda soma o
    pulo de volta do último ponto para a garagem (0).

    Ex.: 0→3 + 3→2 + 2→11 + ... + último→0 = TOTAL DA ROTA
    """
    tour = np.asarray(tour, dtype=int)
    return float(dist[tour, np.roll(tour, -1)].sum())


# =============================================================================
# 3. TÉCNICA 1 - BUSCA GULOSA (HEURÍSTICA DO VIZINHO MAIS PRÓXIMO)
# =============================================================================
def vizinho_mais_proximo(dist: np.ndarray, inicio: int = DEPOSITO) -> Tuple[np.ndarray, float]:
    """
    BUSCA GULOSA (greedy): sempre ir para o ponto mais próximo do atual.

    Passo a passo:
      1. Sai da garagem (ou do ponto inicial);
      2. Olha em volta: qual ponto ainda não fui está mais perto?;
      3. Vai para lá;
      4. Repete até visitar todos e volta para casa.

    É rápido (tempo ≈ 0), mas é "miópe": ele só olha o passo seguinte,
    nunca o caminho inteiro. Por isso, às vezes dá "voltas" desnecessárias.

    Retorna: (a ordem da rota, a distância total em km)
    """
    n = dist.shape[0]
    nao_visitados = set(range(n))
    nao_visitados.remove(inicio)
    tour: List[int] = [inicio]
    atual = inicio

    while nao_visitados:
        # Escolhe o ponto não visitado mais próximo do ponto atual
        proximo = min(nao_visitados, key=lambda j: dist[atual, j])
        tour.append(proximo)
        nao_visitados.remove(proximo)
        atual = proximo

    tour_arr = np.array(tour, dtype=int)
    return tour_arr, custo_tour(tour_arr, dist)


# =============================================================================
# 4. TÉCNICA 2 - ALGORITMO GENÉTICO (COMPUTAÇÃO EVOLUTIVA)
# =============================================================================
@dataclass
class ConfigGA:
    """Ajustes do Algoritmo Genético (pode mexer aqui para testar)."""
    populacao: int = 200            # quantas rotas "vivem" por geração
    geracoes: int = 500             # quantas gerações no máximo
    taxa_crossover: float = 0.90    # chance de cruzar duas rotas (90%)
    taxa_mutacao: float = 0.25      # chance de "mexer" numa rota (25%)
    tamanho_torneio: int = 5        # quantas rotas "disputam" por serem pais
    elitismo: int = 2               # quantas melhores rotas passam intactas
    semente: int = 42               # número fixo => resultados sempre iguais
    parada_sem_melhora: int = 150   # para se não melhorar por N gerações


def inicializar_populacao(pop: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """
    Cria a 1ª geração: `pop` rotas totalmente aleatórias.

    Cada rota é só uma ordem embaralhada dos 16 pontos, ex.:
        [5, 0, 12, 3, 8, ...]  (a ordem original embaralhada)

    A maioria será ruim — é isso que a evolução vai consertar.
    """
    base = np.arange(n)
    return np.array([rng.permutation(base) for _ in range(pop)], dtype=int)


def selecao_torneio(pop: np.ndarray, aptidao: np.ndarray, k: int,
                    rng: np.random.Generator) -> np.ndarray:
    """
    ESCOLHA DOS PAIS por "torneio" (parecido com uma disputa esportiva):

      1. Sorteiam `k` rotas (ex.: 5);
      2. Quem tiver MENOR distância (ou seja, é melhor) vence;
      3. Essa rota vira "pai" para gerar filhos.

    Quanto maior o torneio, mais as melhores rotas dominam a população.
    """
    idx = rng.choice(len(pop), size=k, replace=False)
    vencedor = idx[np.argmin(aptidao[idx])]  # menor distância = vencedor
    return pop[vencedor].copy()


def crossover_ox(pai1: np.ndarray, pai2: np.ndarray,
                 rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """
    CRUZAMENTO OX (Order Crossover) - o coração do método.

    Problema: se cruzarmos rotas do jeito comum, os filhos podem repetir
    um ponto duas vezes (ex.: visitar o Mercado 2x) = rota INVÁLIDA.

    Solução do OX:
      1. Sorteia um trecho do pai1 e copia para o filho (ex.: pontos 2-9);
      2. O resto é preenchido com os pontos do pai2, na ordem em que eles
         aparecem, pulando os que já estão no trecho.

    Assim o filho é sempre uma ordem válida, sem repetição e sem faltar ponto.
    """
    n = len(pai1)
    i, j = sorted(rng.choice(n, size=2, replace=False))  # dois cortes

    filho1 = np.full(n, -1, dtype=int)
    filho2 = np.full(n, -1, dtype=int)

    filho1[i:j + 1] = pai1[i:j + 1]  # copia o trecho do pai1
    filho2[i:j + 1] = pai2[i:j + 1]  # copia o trecho do pai2

    def preencher(vazio: np.ndarray, doador: np.ndarray) -> np.ndarray:
        """Completa as lacunas com os pontos que faltam, na ordem do doador."""
        resto = [g for g in doador if g not in set(vazio[i:j + 1])]
        pos = [p for p in range(n) if vazio[p] == -1]
        for p, g in zip(pos, resto):
            vazio[p] = g
        return vazio

    return preencher(filho1, pai2), preencher(filho2, pai1)


def mutacao_inversao(ind: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    MUTAÇÃO POR INVERSAO (= "mexida" que conserta cruzamentos).

    Pega um trecho da rota e VIRA DE TRÁS PARA FRENTE.
    Isso desfaz os cruzamentos tipo "X" que a rota tinha (como desembaraçar
    um fio).

    Ex.: [0, 1, 2, 3, 4] -> inverte do 2 ao 4 -> [0, 1, 4, 3, 2]
    """
    n = len(ind)
    i, j = sorted(rng.choice(n, size=2, replace=False))
    ind[i:j + 1] = ind[i:j + 1][::-1]
    return ind


def mutacao_swap(ind: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    MUTAÇÃO POR TROCA: simplesmente troca a posição de 2 pontos.
    (Alternativa à inversão; mantida para comparação.)
    """
    n = len(ind)
    i, j = rng.choice(n, size=2, replace=False)
    ind[i], ind[j] = ind[j], ind[i]
    return ind


def algoritmo_genetico(dist: np.ndarray, cfg: ConfigGA,
                       usar_mutacao: str = "inversao",
                       verbose: bool = False) -> Dict:
    """
    O ALGORITMO GENÉTICO completo (a "evolução das rotas").

    Em cada GERAÇÃO acontece:
      1. ELITISMO  -> as 2 melhores rotas passam direto, sem mudar nada;
      2. SELEÇÃO   -> escolhe pais por torneio (os mais aptos);
      3. CRUZAMENTO-> OX combina pai+mãe em filhos novos;
      4. MUTAÇÃO   -> dá uma "mexida" aleatória em alguns filhos;
      5. AVALIAÇÃO -> mede a distância de cada rota da nova geração.

    A melhor rota global é guardada sempre que aparecer uma ainda menor.
    A evolução PARA quando ela não melhora por `parada_sem_melhora` gerações.

    Retorna: dicionário com a melhor rota, a distância, o tempo e o
    histórico (usado internamente para acompanhar a evolução).
    """
    rng = np.random.default_rng(cfg.semente)
    n = dist.shape[0]

    # --- Geração inicial (rotas aleatórias) ---
    pop = inicializar_populacao(cfg.populacao, n, rng)
    aptidao = np.array([custo_tour(ind, dist) for ind in pop])

    melhor_tour = pop[np.argmin(aptidao)].copy()
    melhor_custo = float(np.min(aptidao))
    historico: List[float] = [melhor_custo]  # guardamos a evolução, ponto a ponto
    ger_sem_melhora = 0

    t0 = time.perf_counter()  # cronômetro

    for _ger in range(1, cfg.geracoes + 1):
        # --- 1) ELITISMO: as melhores sobrevivem intactas ---
        ordem = np.argsort(aptidao)  # ordena: menor distância primeiro
        nova_pop = [pop[i].copy() for i in ordem[:cfg.elitismo]]

        # --- Gera os filhos até completar a população ---
        while len(nova_pop) < cfg.populacao:
            # --- 2) SELEÇÃO por torneio ---
            pai1 = selecao_torneio(pop, aptidao, cfg.tamanho_torneio, rng)
            pai2 = selecao_torneio(pop, aptidao, cfg.tamanho_torneio, rng)

            # --- 3) CRUZAMENTO OX ---
            if rng.random() < cfg.taxa_crossover:
                filho1, filho2 = crossover_ox(pai1, pai2, rng)
            else:
                filho1, filho2 = pai1.copy(), pai2.copy()  # às vezes não cruza

            # --- 4) MUTAÇÃO ---
            for filho in (filho1, filho2):
                if rng.random() < cfg.taxa_mutacao:
                    if usar_mutacao == "inversao":
                        mutacao_inversao(filho, rng)
                    else:
                        mutacao_swap(filho, rng)

            nova_pop.extend([filho1, filho2])

        pop = np.array(nova_pop[:cfg.populacao], dtype=int)

        # --- 5) AVALIAÇÃO da nova geração ---
        aptidao = np.array([custo_tour(ind, dist) for ind in pop])

        # Guarda a melhor rota já encontrada (em qualquer geração)
        gen_melhor = float(np.min(aptidao))
        if gen_melhor < melhor_custo - 1e-12:
            melhor_custo = gen_melhor
            melhor_tour = pop[np.argmin(aptidao)].copy()
            ger_sem_melhora = 0
        else:
            ger_sem_melhora += 1  # mais uma geração sem evoluir

        historico.append(melhor_custo)

        if verbose and (_ger % 50 == 0 or _ger == 1):
            print(f"      geração {_ger:>4} | melhor rota hoje: {melhor_custo:.3f} km")

        # --- Critério de parada: se não melhorou há muito tempo, encerra ---
        if ger_sem_melhora >= cfg.parada_sem_melhora:
            if verbose:
                print(f"      -> parou na geração {_ger} (não melhorava mais)")
            break

    tempo = time.perf_counter() - t0

    return {
        "tour": melhor_tour,
        "distancia_km": melhor_custo,
        "tempo_s": tempo,
        "historico": np.array(historico),
        "geracoes_executadas": len(historico) - 1,
    }


# =============================================================================
# 5. O ARQUIVO DE SAÍDA (mapa interativo)
# =============================================================================
def gerar_mapa_interativo(pontos: List[PontoColeta], tour_ga: np.ndarray,
                          tour_nn: np.ndarray,
                          dist_ga: float | None = None,
                          dist_nn: float | None = None) -> None:
    """
    Monta o MAPA INTERATIVO (igual um Google Maps da rota).

    O arquivo é salvo SEMPRE dentro da pasta deste script (tsp_esperanca/),
    usando o caminho absoluto baseado em __file__ — funciona de qualquer
    diretório a partir do qual o script for executado.

    Abra o arquivo .html no navegador e você verá:
      · Casa vermelha = garagem (início/fim);
      · Bolinhas azuis = os 16 pontos de coleta;
      · Linha VERDE = rota do Algoritmo Genético (a boa);
      · Linha VERMELHA tracejada = rota da busca gulosa (a pior).

    As duas rotas ficam em CAMADAS INDEPENDENTES (folium.FeatureGroup) e um
    painel de botões no canto superior direito liga/desliga cada uma sem
    recarregar a página:
      · 🟢 só o Algoritmo Genético;
      · 🔴 só o Vizinho Mais Próximo;
      · 🔄 as duas (comparação lado a lado).
    Os marcadores (garagem + pontos) NÃO entram nessas camadas: eles ficam
    sempre visíveis, independente da rota escolhida.

    Dá para arrastar, dar zoom e clicar nos pontos para ver o nome!
    """
    caminho_mapa = DIRETORIO_ATUAL / "mapa_rotas_esperanca.html"
    # Centro do mapa = média de todas as coordenadas (fica no meio da cidade)
    centro = [np.mean([p.latitude for p in pontos]),
              np.mean([p.longitude for p in pontos])]
    mapa = folium.Map(location=centro, zoom_start=14,
                      tiles="OpenStreetMap", control_scale=True)

    # --- Marcador da garagem (casa vermelha) ---
    folium.Marker(
        location=[pontos[DEPOSITO].latitude, pontos[DEPOSITO].longitude],
        popup=folium.Popup(f"<b>GARAGEM (início e fim)</b><br>{pontos[DEPOSITO].nome}",
                           max_width=260),
        tooltip="Garagem - início/fim da rota",
        icon=folium.Icon(color="red", icon="home", prefix="fa"),
    ).add_to(mapa)

    # --- Bolinhas dos demais 15 pontos (clique para ver os detalhes) ---
    for i, p in enumerate(pontos):
        if i == DEPOSITO:
            continue
        folium.CircleMarker(
            location=[p.latitude, p.longitude],
            radius=6,
            color="#1f77b4",
            fill=True,
            fill_opacity=0.85,
            popup=folium.Popup(
                f"<b>{p.nome}</b><br>Bairro: {p.bairro}<br>"
                f"Lat: {p.latitude:.4f} | Lon: {p.longitude:.4f}",
                max_width=300),
            tooltip=f"Ponto {i:02d} - {p.nome}",
        ).add_to(mapa)

    # --- CAMADA 1 (verde): rota do Algoritmo Genético (a boa) ---
    coords_ga = [[pontos[i].latitude, pontos[i].longitude] for i in tour_ga]
    coords_ga.append(coords_ga[0])  # fecha o circuito (volta para a garagem)
    camada_ga = folium.FeatureGroup(name="Rota do Algoritmo Genético (verde)",
                                    show=True)
    folium.PolyLine(coords_ga, color="#2ca02c", weight=4.0, opacity=0.9,
                    tooltip="Rota do Algoritmo Genético (a melhor)").add_to(camada_ga)
    camada_ga.add_to(mapa)

    # --- CAMADA 2 (vermelha): rota do Vizinho Mais Próximo (a pior) ---
    coords_nn = [[pontos[i].latitude, pontos[i].longitude] for i in tour_nn]
    coords_nn.append(coords_nn[0])
    camada_nn = folium.FeatureGroup(name="Rota do Vizinho Mais Próximo (vermelha)",
                                    show=True)
    folium.PolyLine(coords_nn, color="#d62728", weight=2.5, opacity=0.75,
                    dash_array="8 6",
                    tooltip="Rota do Vizinho Mais Próximo (a simples)").add_to(camada_nn)
    camada_nn.add_to(mapa)

    # Nomes das variáveis JS geradas pelo folium (mapa + as 2 camadas).
    # São lidos agora em Python e injetados no JavaScript do painel.
    nome_js_mapa = mapa.get_name()
    nome_js_ga = camada_ga.get_name()
    nome_js_nn = camada_nn.get_name()

    # --- Rótulos dos botões (com a distância, quando conhecida) ---
    rotulo_ga = "🟢 Apenas Algoritmo Genético"
    rotulo_nn = "🔴 Apenas Vizinho Mais Próximo"
    if dist_ga is not None:
        rotulo_ga += f" ({dist_ga:.2f} km)"
    if dist_nn is not None:
        rotulo_nn += f" ({dist_nn:.2f} km)"

    estilo_botao = ("display:block; width:100%; margin-top:6px; padding:7px 9px; "
                    "border:1px solid #bbb; border-radius:5px; cursor:pointer; "
                    "font-family:sans-serif; font-size:12px; text-align:left; "
                    "background:#f4f4f4; color:#222;")
    estilo_ativo = "background:#333 !important; color:#fff !important; font-weight:bold;"

    # --- Caixinha de legenda ---
    legenda = f"""
    <div style="position: fixed; bottom: 30px; left: 30px; z-index: 9999;
                background: white; padding: 10px 14px; border: 1px solid #999;
                border-radius: 6px; font-family: sans-serif; font-size: 12px;
                box-shadow: 0 1px 6px rgba(0,0,0,0.25);">
      <b>Coleta Seletiva - Esperança/PB</b><br>
      <span style="color:#2ca02c;">&#9632;</span> Rota do Algoritmo Genético (a melhor)<br>
      <span style="color:#d62728;">&#9632;</span> Rota do Vizinho Mais Próximo (a simples)<br>
      <span style="color:#1f77b4;">&#9679;</span> Ponto de coleta / equipamento público<br>
      <span style="color:#d62728;">&#8962;</span> Garagem (início e fim)
    </div>
    """
    mapa.get_root().html.add_child(folium.Element(legenda))

    # --- PAINEL DE BOTÕES: alterna qual rota aparece no mapa ---
    # O JavaScript abaixo só roda no CLIQUE, quando o mapa e as camadas já
    # existem; por isso dá para usar direto as variáveis geradas pelo folium.
    painel = f"""
    <div id="painel-rotas" style="position: fixed; top: 12px; right: 12px;
                z-index: 9999; background: white; padding: 10px 12px;
                border: 1px solid #999; border-radius: 8px;
                font-family: sans-serif; font-size: 12px; width: 250px;
                box-shadow: 0 1px 6px rgba(0,0,0,0.3);">
      <b style="font-size:13px;">Alternar rota no mapa</b>
      <span style="color:#666;">(clique para ver uma rota por vez)</span>
      <button id="btn-rota-ga" onclick="alternarRotas('ga')"
              style="{estilo_botao}">{rotulo_ga}</button>
      <button id="btn-rota-nn" onclick="alternarRotas('nn')"
              style="{estilo_botao}">{rotulo_nn}</button>
      <button id="btn-rota-ambas" onclick="alternarRotas('ambas')"
              style="{estilo_botao} {estilo_ativo}">🔄 Mostrar Ambas (comparar)</button>
    </div>

    <script>
      function alternarRotas(modo) {{
        if (typeof {nome_js_mapa} === 'undefined') {{ return; }}
        var mapa = {nome_js_mapa};
        var camadaGA = {nome_js_ga};
        var camadaNN = {nome_js_nn};

        function mostrar(camada, visivel) {{
          if (visivel) {{
            if (!mapa.hasLayer(camada)) {{ mapa.addLayer(camada); }}
          }} else {{
            if (mapa.hasLayer(camada)) {{ mapa.removeLayer(camada); }}
          }}
        }}

        // Os marcadores (garagem e pontos) ficam FORA dessas camadas,
        // por isso continuam sempre visíveis.
        mostrar(camadaGA, modo === 'ga' || modo === 'ambas');
        mostrar(camadaNN, modo === 'nn' || modo === 'ambas');

        var ids = {{ga: 'btn-rota-ga', nn: 'btn-rota-nn', ambas: 'btn-rota-ambas'}};
        for (var chave in ids) {{
          var botao = document.getElementById(ids[chave]);
          if (!botao) {{ continue; }}
          if (chave === modo) {{
            botao.style.background = '#333';
            botao.style.color = '#fff';
            botao.style.fontWeight = 'bold';
          }} else {{
            botao.style.background = '#f4f4f4';
            botao.style.color = '#222';
            botao.style.fontWeight = 'normal';
          }}
        }}
      }}
    </script>
    """
    mapa.get_root().html.add_child(folium.Element(painel))

    mapa.save(str(caminho_mapa))
    print(f"   [OK] Mapa interativo salvo em: {caminho_mapa}")
    print("        -> abra no navegador e use os botões do canto superior direito")
    print("           para alternar entre as rotas (verde / vermelha / ambas).")


# =============================================================================
# 6. PROGRAMA PRINCIPAL (é daqui que tudo começa quando você roda o arquivo)
# =============================================================================
def main() -> None:
    """Executa o projeto do início ao fim e explica tudo em linguagem simples."""

    def titulo(texto: str) -> None:
        print("\n" + "=" * 74)
        print(f"  {texto}")
        print("=" * 74)

    titulo("OTIMIZAÇÃO DE ROTAS DE COLETA SELETIVA - ESPERANÇA/PB")
    print("""
  Disciplina: Inteligência Artificial | Problema do Caixeiro Viajante (TSP)

  Pergunta do projeto:
     "Qual a melhor ordem para o caminhão de reciclagem visitar 16 pontos
      da cidade, dirigindo o MENOS possível?"

  Duas técnicas de IA serão comparadas:
     [1] Vizinho Mais Próximo -> busca gulosa (sempre vai no mais perto)
     [2] Algoritmo Genético   -> computação evolutiva (evolui boas rotas)
""")

    # ---------------------------------------------------------------------
    # 6.1 Lista os pontos da cidade
    # ---------------------------------------------------------------------
    pontos = PONTOS
    n = len(pontos)
    dist = construir_matriz_distancias(pontos)

    titulo(f"PASSO 1 - Os {n} pontos que o caminhão precisa visitar")
    df_pontos = pd.DataFrame(
        {
            "Nº": range(n),
            "Ponto": [p.nome for p in pontos],
            "Bairro": [p.bairro for p in pontos],
            "Latitude": [p.latitude for p in pontos],
            "Longitude": [p.longitude for p in pontos],
        }
    )
    print(df_pontos.to_string(index=False))
    print(f"""
  -> O ponto nº 0 é a GARAGEM: é de lá que o caminhão sai e para onde ele
     sempre volta no final do turno.
""")

    # ---------------------------------------------------------------------
    # 6.2 Mostra a tabela de distâncias
    # ---------------------------------------------------------------------
    titulo("PASSO 2 - Calculando as distâncias entre os pontos")
    print(f"""
  Fórmula de Haversine (matemática da Terra), tudo feito aqui dentro,
  sem depender do Google Maps.

  Resultado: distâncias entre dois quaisquer pontos:
     · mais perto ......... {dist[dist > 0].min():.3f} km
     · mais longe ........ {dist.max():.3f} km
     · em média .......... {dist[dist > 0].mean():.3f} km
  -> Foi montada uma tabela {n}x{n} (16 linhas x 16 colunas) de distâncias.
""")

    # ---------------------------------------------------------------------
    # 6.3 Técnica 1: Vizinho Mais Próximo (busca gulosa)
    # ---------------------------------------------------------------------
    titulo("PASSO 3 - Técnica 1: BUSCA GULOSA (Vizinho Mais Próximo)")
    print("""
  Como funciona: "estou na garagem, vou no lugar mais perto. De lá, vou no
  mais próximo que ainda não fui, e assim até visitar todos."
""")
    t0 = time.perf_counter()
    tour_nn, dist_nn = vizinho_mais_proximo(dist, inicio=DEPOSITO)
    tempo_nn = time.perf_counter() - t0
    print(f"  RESULTADO: rota de {dist_nn:.3f} km (levou {tempo_nn:.4f} segundos)")
    print("  Ordem da rota:")
    print("     " + "  ->  ".join(f"{pontos[i].nome.split('/')[0].strip()[:22]}"
                                if i != DEPOSITO else "GARAGEM"
                                for i in list(tour_nn) + [DEPOSITO]))
    print(f"\n  Resumo: {dist_nn:.2f} km percorridos. É a nossa REFERÊNCIA para bater.")

    # ---------------------------------------------------------------------
    # 6.4 Técnica 2: Algoritmo Genético (computação evolutiva)
    # ---------------------------------------------------------------------
    titulo("PASSO 4 - Técnica 2: ALGORITMO GENÉTICO (computação evolutiva)")
    cfg = ConfigGA()
    print(f"""
  Como funciona: um algoritmo genético (busca evolutiva aplicada a rotas).
     · população ...... {cfg.populacao} rotas aleatórias vivem por geração
     · seleção ....... torneio de {cfg.tamanho_torneio} (os melhores "disputam" para serem pais)
     · cruzamento .... OX combina pai+mãe (sem repetir pontos)
     · mutação ....... {int(cfg.taxa_mutacao * 100)}% de chance de inverter um trecho (desfaz cruzamentos)
     · elitismo ....... as {cfg.elitismo} melhores passam direto, sem mudar
""")
    print("  A evolução começou, aguarde uns segundos...")
    resultado_ga = algoritmo_genetico(dist, cfg, usar_mutacao="inversao", verbose=True)
    tour_ga = resultado_ga["tour"]
    dist_ga = resultado_ga["distancia_km"]
    tempo_ga = resultado_ga["tempo_s"]

    print(f"\n  RESULTADO: rota de {dist_ga:.3f} km (levou {tempo_ga:.2f} segundos)")
    print(f"  Aprendeu em {resultado_ga['geracoes_executadas']} gerações.")
    print("  Ordem da rota:")
    print("     " + "  ->  ".join(f"{pontos[i].nome.split('/')[0].strip()[:22]}"
                                if i != DEPOSITO else "GARAGEM"
                                for i in list(tour_ga) + [DEPOSITO]))

    # ---------------------------------------------------------------------
    # 6.5 Comparação final
    # ---------------------------------------------------------------------
    titulo("PASSO 5 - QUEM FOI MELHOR? (resultado final)")
    reducao_km = dist_nn - dist_ga
    ganho_pct = (reducao_km / dist_nn) * 100.0

    tabela = pd.DataFrame(
        {
            "Técnica de IA": ["[1] Busca Gulosa (Vizinho Mais Próximo)",
                             "[2] Algoritmo Genético (evolutivo)"],
            "Distância (km)": [round(dist_nn, 3), round(dist_ga, 3)],
            "Tempo (segundos)": [round(tempo_nn, 4), round(tempo_ga, 2)],
        }
    )
    print("\n" + tabela.to_string(index=False))

    print(f"""
  ---------------------------------------------
   GANHO DO ALGORITMO GENÉTICO
  ---------------------------------------------
   · A rota encurtou {reducao_km:.3f} km a cada viagem
   · Isso representa {ganho_pct:.2f}% de economia de caminho
  ---------------------------------------------

  Na prática, considerando 22 dias úteis com 2 rotas por dia (44 viagens/mês):
     -> economia de aproximadamente {reducao_km * 44:.1f} km por mês
     -> cerca de {reducao_km * 44 * 12:.0f} km por ano a menos
        (menos combustível, menos desgaste do caminhão e menos poluição)
""")

    # ---------------------------------------------------------------------
    # 6.6 Gera o arquivo de saída (mapa interativo)
    # ---------------------------------------------------------------------
    gerar_mapa_interativo(pontos, tour_ga, tour_nn,
                          dist_ga=dist_ga, dist_nn=dist_nn)


if __name__ == "__main__":
    main()
