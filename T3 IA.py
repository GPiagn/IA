from linear_algebraaa import dot
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import math
import random
import os

os.makedirs('/home/claude/graficos_final', exist_ok=True)

# ====================== FUNÇÃO ALVO ======================
def funcao_alvo(x):
    """f(x) = sin(x) * (-cos(x)) — x em radianos"""
    return [math.sin(x) * (-math.cos(x))]

# ====================== FUNÇÕES DA REDE ======================
def sigmoid(t):
    try:
        return (2 / (1 + math.exp(-t))) - 1
    except OverflowError:
        return -1.0 if t < 0 else 1.0

def neuronio_MCP(pesos, entradas):
    uk = dot(pesos, entradas)
    return sigmoid(uk)

def feed_forward(rede_neural, vetor_entrada):
    vetor_saida = []
    for camada in rede_neural:
        entrada_com_bias = vetor_entrada + [1]
        saida = [neuronio_MCP(neuronio, entrada_com_bias) for neuronio in camada]
        vetor_saida.append(saida)
        vetor_entrada = saida
    return vetor_saida

def backpropagation(rede_neural, vetor_entrada, vetor_saida_desejada, alpha):
    saidas_intermediarias, saidas_neuronios = feed_forward(rede_neural, vetor_entrada)

    # Delta da camada de saída: erro = desejada - obtida (CORRIGIDO)
    deltas_saida = []
    for i, saida in enumerate(saidas_neuronios):
        derivada = 0.5 * (1 + saida) * (1 - saida)
        erro = vetor_saida_desejada[i] - saida
        deltas_saida.append(derivada * erro * alpha)

    # Atualiza pesos da camada de saída
    for i, neuronio_saida in enumerate(rede_neural[-1]):
        for j, saida_int in enumerate(saidas_intermediarias + [1]):
            neuronio_saida[j] += deltas_saida[i] * saida_int

    # Delta da camada oculta: sem alpha duplicado (CORRIGIDO)
    deltas_oculta = []
    for i, saida_int in enumerate(saidas_intermediarias):
        derivada = 0.5 * (1 + saida_int) * (1 - saida_int)
        soma_erro = dot(deltas_saida, [n[i] for n in rede_neural[-1]])
        deltas_oculta.append(derivada * soma_erro)

    # Atualiza pesos da camada oculta
    for i, neuronio_oculto in enumerate(rede_neural[0]):
        for j, entrada in enumerate(vetor_entrada + [1]):
            neuronio_oculto[j] += deltas_oculta[i] * entrada

# ====================== TREINO ======================
def treinar_rede(n_oculta, alpha, ciclos):
    random.seed(42)
    camada_oculta = [[random.uniform(-0.5, 0.5) for _ in range(2)]  # 1 entrada + 1 bias
                     for _ in range(n_oculta)]
    camada_saida  = [[random.uniform(-0.5, 0.5) for _ in range(n_oculta + 1)]]
    rede_neural   = [camada_oculta, camada_saida]

    # Entrada normalizada: ângulo em radianos (0 a 2π), 360 pontos
    xs = [2 * math.pi * g / 360 for g in range(360)]

    for _ in range(ciclos):
        for x in xs:
            backpropagation(rede_neural, [x], funcao_alvo(x), alpha)

    return rede_neural

def plot_e_salvar(n_oculta, alpha, ciclos, idx):
    rede   = treinar_rede(n_oculta, alpha, ciclos)
    graus  = list(range(360))
    xs     = [2 * math.pi * g / 360 for g in graus]
    y_real = [funcao_alvo(x)[0] for x in xs]
    y_pred = [feed_forward(rede, [x])[-1][0] for x in xs]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(graus, y_real, 'b-',  linewidth=2, label='Função real: sin(x)·(-cos(x))')
    ax.plot(graus, y_pred, 'r--', linewidth=2,
            label=f'Rede ({n_oculta} neurônios, α={alpha})')
    ax.set_title(
        f'Aproximação Funcional — {n_oculta} neurônios | α = {alpha} | {ciclos} ciclos')
    ax.set_xlabel('Ângulo (graus)')
    ax.set_ylabel('f(x)')
    ax.legend()
    ax.grid(True)
    path = (f'/home/claude/graficos_final/'
            f'graf_{idx}_n{n_oculta}_a{str(alpha).replace(".","")}.png')
    fig.savefig(path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    print(f"  [{idx}/9] n={n_oculta}  α={alpha}  → {path}")
    return path

# ====================== 9 EXPERIMENTOS ======================
CICLOS = 5000

experimentos = [
    (3, 0.08, 1),
    (3, 0.10, 2),
    (3, 0.40, 3),
    (6, 0.08, 4),
    (6, 0.10, 5),
    (6, 0.40, 6),
    (8, 0.08, 7),
    (8, 0.10, 8),
    (8, 0.40, 9),
]

print(f"Gerando {len(experimentos)} gráficos ({CICLOS} ciclos cada)...")
for n, a, i in experimentos:
    plot_e_salvar(n, a, CICLOS, i)

print("Concluído!")