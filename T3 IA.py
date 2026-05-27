from linear_algebra import dot
import matplotlib.pyplot as plt
import math
import random

# ====================== FUNÇÃO ALVO ======================
def funcao_alvo(x):
    """f(x) = sin(x) * (-cos(x))"""
    return [math.sin(math.pi/180 * x) * (-math.cos(math.pi/180 * x))]

# ====================== FUNÇÕES DA REDE ======================
def sigmoid(t):
    return (2 / (1 + math.exp(-t))) - 1

def neuronio_MCP(pesos, entradas):
    uk = dot(pesos, entradas)
    return sigmoid(uk)

def feed_foward(rede_neural, vetor_entrada):
    vetor_saida = []
    for camada in rede_neural:
        entrada_com_bias = vetor_entrada + [1]  # bias
        saida = [neuronio_MCP(neuronio, entrada_com_bias) for neuronio in camada]
        vetor_saida.append(saida)
        vetor_entrada = saida
    return vetor_saida

def backpropagation(rede_neural, vetor_entrada, vetor_saida, alpha):
    saidas_intermediarias, saidas_neuronios = feed_foward(rede_neural, vetor_entrada)
    
    # Delta na saída
    deltas_saida = []
    for i, saida in enumerate(saidas_neuronios):
        derivada = 0.5 * (1 + saida) * (1 - saida)
        erro = saida - vetor_saida[i]
        deltas_saida.append(derivada * erro * alpha)
    
    # Atualiza pesos da camada de saída
    for i, neuronio_saida in enumerate(rede_neural[-1]):
        for j, saida_int in enumerate(saidas_intermediarias + [1]):
            neuronio_saida[j] -= deltas_saida[i] * saida_int
    
    # Retropropagação para camada oculta
    deltas_oculta = []
    for i, saida_int in enumerate(saidas_intermediarias):
        derivada = 0.5 * (1 + saida_int) * (1 - saida_int)
        soma_erro = dot(deltas_saida, [n[i] for n in rede_neural[-1]])
        deltas_oculta.append(derivada * soma_erro * alpha)
    
    # Atualiza pesos da camada oculta
    for i, neuronio_oculto in enumerate(rede_neural[0]):
        for j, entrada in enumerate(vetor_entrada + [1]):
            neuronio_oculto[j] -= deltas_oculta[i] * entrada

# ====================== EXPERIMENTOS ======================
def treinar_rede(n_oculta=6, alpha=0.1, ciclos=800):
    random.seed(42)  # reprodutibilidade
    
    # Inicializa rede
    camada_oculta = [[random.random() for _ in range(2)] for _ in range(n_oculta)]   # +1 bias
    camada_saida = [[random.random() for _ in range(n_oculta + 1)] for _ in range(1)]
    rede_neural = [camada_oculta, camada_saida]
    
    # Treinamento
    for _ in range(ciclos):
        for x in range(360):
            entrada = [x]                    # entrada = ângulo
            saida_desejada = funcao_alvo(x)
            backpropagation(rede_neural, entrada, saida_desejada, alpha)
    
    return rede_neural

def plot_comparacao(n_oculta, alpha, ciclos=800):
    rede = treinar_rede(n_oculta, alpha, ciclos)
    
    x_vals = list(range(360))
    y_real = [funcao_alvo(x)[0] for x in x_vals]
    y_pred = []
    
    for x in x_vals:
        saida = feed_foward(rede, [x])[-1][0]
        y_pred.append(saida)
    
    plt.figure(figsize=(10, 6))
    plt.plot(x_vals, y_real, 'b-', linewidth=2, label='Função Real: sin(x)(-cos(x))')
    plt.plot(x_vals, y_pred, 'r--', linewidth=2, label=f'Rede ({n_oculta} neurônios, α={alpha})')
    plt.title(f'Aproximação Funcional - {n_oculta} neurônios | α = {alpha}')
    plt.xlabel('Ângulo (graus)')
    plt.ylabel('f(x)')
    plt.legend()
    plt.grid(True)
    plt.show()

# ====================== EXECUÇÃO DOS EXPERIMENTOS ======================
print("=== TRABALHO 3 - Aproximação Funcional ===\n")

# a) Variar taxa de aprendizagem (6 neurônios)
print("a) Variando α (6 neurônios):")
plot_comparacao(8, 0.4)
#plot_comparacao(6, 0.10)
#plot_comparacao(6, 0.40)

# b) Variar número de neurônios (α = 0.1)
#print("\nb) Variando número de neurônios (α=0.1):")
#plot_comparacao(3, 0.10)
#plot_comparacao(6, 0.10)
#plot_comparacao(8, 0.10)