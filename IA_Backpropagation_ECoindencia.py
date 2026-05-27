from linear_algebraaa import dot
import math

def sigmoid(t):
    return (2 / (1 + math.exp(-t))) - 1

def neuronio_MCP(pesos, entradas):
    uk = dot(pesos, entradas)
    return sigmoid(uk)

def feed_forward(rede_xor, vetor_entrada):
    vetor_saida = []
    for camada in rede_xor:
        entrada_com_bias = vetor_entrada + [1]
        saida = [neuronio_MCP(neuronio, entrada_com_bias) for neuronio in camada]
        vetor_saida.append(saida)
        vetor_entrada = saida
    return vetor_saida

def backpropagation(rede_xor, vetor_entrada, vetor_saida_desejada, alpha):
    #feed_forward retorna as saídas intermediárias e as saídas dos neurônios
    saidas_intermediarias, saidas_neuronios = feed_forward(rede_xor, vetor_entrada)
    #0.5 * alpha * (1 + saida) * (1 - saida) calcula a derivada da função de ativação sigmoid
    deltas_saida = [(0.5 * (1 + saida) * (1 - saida)) * (vetor_saida_desejada[i] - saida) * alpha
                    for i, saida in enumerate(saidas_neuronios)]
    
    #função enumerate desmembra a lista em índices e valores, permitindo iterar sobre ambos simultaneamente
    #ajuste dos pesos da camada de saída
    for i, neuronio_saida in enumerate(rede_xor[-1]):
        for j, saida_int in enumerate(saidas_intermediarias + [1]):
            neuronio_saida[j] += deltas_saida[i] * saida_int
    
    #retropropagação do erro para a camada intermediária
    deltas_intermediarios = [0.5 * alpha * (1 + saida_int) * (1 - saida_int) *
                              dot(deltas_saida, [n[i] for n in rede_xor[-1]])
                                for i, saida_int in enumerate(saidas_intermediarias)]
    
    #ajuste dos pesos da camada intermediária
    for i, neuronio_intermediario in enumerate(rede_xor[0]):
        for j, entrada in enumerate(vetor_entrada + [1]):
            neuronio_intermediario[j] += deltas_intermediarios[i] * entrada

camada_intermediaria = [[-0.1, -1.1, 1.55], [-0.91, -0.81, 0.125]]
camada_saida = [[0.2, -2.1, 0.98]]
rede_xor = [camada_intermediaria, camada_saida]

print("Camada intermediaria = ", camada_intermediaria)
print("Camada de saida = ", camada_saida)

entradas = [[0, 0], [0, 1], [1, 0], [1, 1]]
saidas_desejadas = [[1], [0], [0], [1]]

#TREINAMENTO DA REDE NEURAL
for i in range(30000):
    for vetor_entrada, vetor_saida in zip(entradas, saidas):
        backpropagation(rede_xor, vetor_entrada, vetor_saida)

print("pesos sinapticos atualizados \n", "camada intermediaria = ", camada_intermediaria, "\ncamada de saida = ", camada_saida)

#TESTE DA REDE NEURAL
for x in [0, 1]:
    for y in [0, 1]:
        print(x,"COINCIDENCIA",y,"= ", feed_forward(rede_xor, [x, y])[-1])
        