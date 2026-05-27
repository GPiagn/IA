from linear_algebraaa import dot
import math, random

def sigmoid(t):
    return 1 / (1 + math.exp(-t))

def neuronio_MCP(pesos, entradas):
    uk = dot(pesos, entradas)
    return sigmoid(uk)

def feed_forward(rede_xor, vetor_entrada):

    vetor_saida = []

    for ponteiro in rede_xor:
        entrada_com_bias = vetor_entrada + [1] #adiciona bias ao vetor de entrada
        saida = [neuronio_MCP(neuronio, entrada_com_bias) #calcula a saida para a camada de rede
                 for neuronio in ponteiro] 
        vetor_saida.append(saida) #adiciona ao vetor de saida

        #a entrada para a proxima camada é a saída desta etapa
        vetor_entrada = saida

    return vetor_saida

def backpropagation (rede_neural, vetor_entrada, vetor_saida):
    #feed_foward calcula a saida dos neuronios usando sigmoid
    saidas_intermediarias, saidas_neuronios = feed_forward(rede_neural,vetor_entrada)
    #0.5 * alpha * (1 - output) calculo da derivada da sigmoid """0,5 * (output - vetor_saida[i]) erro quadrático"
    deltas_saida = [saida * (1 - saida) * (saida - vetor_saida[i]) * alpha
                    for i, saida in enumerate(saidas_neuronios)]
    #ajuste dos pesos sinápticos para camada de saída (rede_neural[-l])
    for i, neuronio_saida in enumerate(rede_neural[-1]):
        for j, saida_intermediaria in enumerate(saidas_intermediarias + [1]):
            neuronio_saida[j] -= deltas_saida[i] * saida_intermediaria

    deltas_intermediarios = [saida_intermediaria * (1 - saida_intermediaria) *
                                dot(deltas_saida, [n[i] for n in rede_neural[-1]])
                                for i, saida_intermediaria in enumerate(saidas_intermediarias)]
    
    #ajuste dos pesos sinápticos para camadas intermediarias (network[0])
    for i, neuronio_intermediario in enumerate(rede_neural[0]):
        for j, entrada in enumerate(vetor_entrada + [1]):
            neuronio_intermediario[j] -= deltas_intermediarios[i] * entrada

if __name__ == "__main__":
    lista_treino = [
        """11111
           1...1
           1...1
           1...1
           11111""",
        """..1..
           ..1..
           ..1..
           ..1..
           ..1..""",
        """11111
           ....1
           11111
           1....
           11111""",
        """11111
           ....1
           11111
           ....1
           11111""",
        """1...1
           1...1
           11111
           ....1
           ....1""",
        """11111
           1....
           11111
           ....1
           11111""",
        """11111
           1....
           11111
           1...1
           11111""",
        """11111
           ....1
           ....1
           ....1
           ....1""",
        """11111
           1...1
           11111
           1...1
           11111""",
        """11111
            1...1
            11111
            ....1
            11111"""
    ]

    def make_digit(dados_treino):
        return [1 if c == "1" else 0 
                for linha in dados_treino.split("\n")
                for c in linha.strip()]
    
    caracteres_numericos = list(map(make_digit, lista_treino))
    print("\nVetores de entrada: INPUTS\n",caracteres_numericos)

    saidas = [[1 if i == j else 0 for i in range(10)] 
              for j in range(10)]
    
    random.seed(0)
    dimensao_entrada = 25
    neuronios_ocultos = 5
    dimentsao_saida = 10

    camada_intermediaria = [[random.random() for _ in range(dimensao_entrada + 1)]
                            for _ in range(neuronios_ocultos)]
    
    camada_saida = [[random.random() for _ in range(neuronios_ocultos + 1)]
                    for _ in range(dimentsao_saida)]
    
    rede_neural = [camada_intermediaria, camada_saida]

    for _ in range(10000):
        for vetor_entrada, vetor_saida in zip(caracteres_numericos, saidas):
            backpropagation(rede_neural, vetor_entrada, vetor_saida)

    def predict(entrada_teste):
        return feed_forward(rede_neural, entrada_teste)[-1]
    
    #TESTES DAS ENTRADAS TREINADAS
    for i, numeros in enumerate(caracteres_numericos):
        saidas_redes = predict(numeros)
        print(i, [round(p,2) for p in saidas_redes])

#TESTES DE DIGITOS NUMERICOS QUE NAO FORAM TREINADOS
    print(""".@@@.
             ...@@
             ..@@..
             ...@@
             .@@@.""")
    
    print([round(p,2) for x in 
           predict([0,1,1,1,0,
                    0,0,0,1,1,
                    0,0,1,1,0,
                    0,0,0,1,1,
                    0,1,1,1,0])])
    
    print("interpreta como digito 3 com vestigios do dígito 9")

    print(""".@@@.
             @..@@
             .@@@..
             @..@@
             .@@@.""")
    
    print([round(p,2) for x in 
           predict([0,1,1,1,0,
                    1,0,0,1,1,
                    0,1,1,1,0,
                    1,0,0,1,1,
                    0,1,1,1,0])])
    
    print("interpreta como possível dígito 8 com vestigios do dígito 9")