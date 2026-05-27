from linear_algebraaa import dot
import math

def funcao_sigmoid(t):
    return 1 / (1 + math.exp(-t))

def neuronio_MCP(pesos, entradas):
    uk = dot(pesos, entradas)
    return funcao_sigmoid(uk)

def feed_forward(rede_xor, vetor_entrada):
    """Recebe uma rede neural (representada como uma lista de listas de listas de pesos)
    e retorna a saída da propagação direta da entrada"""

    vetor_saida = []
    for ponteiro in rede_xor:
        entrada_com_bias = vetor_entrada + [1]  # Adiciona o bias à entrada
        saida = [neuronio_MCP(neuronio, entrada_com_bias) for neuronio in ponteiro]
        vetor_saida.append(saida)
        vetor_entrada = saida  # A saída da camada atual se torna a entrada da próxima camada
    return vetor_saida

sinapses_xor = [#camada oculta
                [[20, 20, -30], #Neuronio AND
                 [20, 20, -10]], #Neuronio OR
                #camada de saída
                [[-60, 60, -30]]] #Neuronio XOR

for x in [0, 1]:
    for y in [0, 1]:
        print(x, " EXCLUSIVO ", y, " = ", feed_forward(sinapses_xor, [x, y])[-1][0])