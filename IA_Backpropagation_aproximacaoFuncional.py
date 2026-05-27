from linear_algebraaa import dot
import matplotlib.pyplot as plt
import numpy as np
import math #pg 56 - Summerfiel
import math, random

def sigmoid(t):
    return ((2 / (1 + math.exp(-t)))-1)

def neuronio_MCP (pesos, entradas):
    uk = dot(pesos, entradas)
    return sigmoid(uk)

def feed_foward(rede_xor, vetor_entrada):
    """recebe uma rede neural (representada como uma lista de listas de listas de pesos)
    e retorna a saída da propagação direta da entrada"""

    vetor_saida = []

    for ponteiro in rede_xor:
        entrada_com_bias = vetor_entrada + [1] #adiciona bias ao vetor de entrada
        saida = [neuronio_MCP(neuronio, entrada_com_bias) #calcula a saida para a camada de rede
                 for neuronio in ponteiro] 
        vetor_saida.append(saida) #adiciona ao vetor de saida

        #a entrada para a proxima camada é a saída desta etapa
        vetor_entrada = saida

    return vetor_saida

alpha = 0.08
def backpropagation (rede_neural, vetor_entrada, vetor_saida):
    #feed_foward calcula a saida dos neuronios usando sigmoid
    saidas_intermediarias, saidas_neuronios = feed_foward(rede_neural,vetor_entrada)
    #0.5 * alpha * (1 - output) calculo da derivada da sigmoid """0,5 * (output - vetor_saida[i]) erro quadrático"
    deltas_saida = [(0.5 * (1 + saida) * (1 - saida)) * (saida - vetor_saida[i]) * alpha
                    for i, saida in enumerate(saidas_neuronios)]
    
    #ajuste dos pesos sinápticos para camada de saída (rede_neural[-l])
    for i, neuronio_saida in enumerate(rede_neural[-1]):
        for j, saida_intermediaria in enumerate(saidas_intermediarias + [1]):
            neuronio_saida[j] -= deltas_saida[i] * saida_intermediaria

    #0.5 * alpha * (l + output) * (l - output) calculoa da derividade sigmoid
    #retro propagação do erro para camadas intermediárias
    deltas_intermediarios = [0.5 * alpha * (1 + saida_intermediaria) * (1 - saida_intermediaria) *
                             dot(deltas_saida, [n[i] for n in rede_neural[-1]])
                             for i, saida_intermediaria in enumerate(saidas_intermediarias)]
    
    #ajuste dos pesos sinápticos para camadas intermediarias (network[0])
    for i, neuronio_intermediario in enumerate(rede_neural[0]):
        for j, input in enumerate(vetor_entrada + [1]):
            neuronio_intermediario[j] -= deltas_intermediarios[i] * input

def seno(x):#função a ser aproximada pela rede neural
    seno = [math.sin(math.pi/180 * x) * (-math.cos(math.pi/180 * x))] #seno é uma lista
    #[(0.8+(math.sin(math.pi/180*x)*math.sin(2*math.pi/180*x)))*0.5]
    return [seno]

def teste(x):
    #seno = [i for i in range(360)]
    #for x in range(360)
    teste = [math.sin(math.pi/180 * x) * (-math.cos(math.pi/180 * x))]
    return [teste]

def predict(entrada_teste):
    return feed_foward(rede_neural, entrada_teste)[-1]

entrada = []
saida_desejada = []
for x in range(360):
    seno_a = seno(x)

#TREINAMENTO REDE NEURAL
random.seed(0) #valores iniciais de pesos sinápticos
neuronios_entrada = 1 #dimensão do valor de entrada
neuronios_intermediarios = 3 #numero de neuronios na camada intermediaria
neuronios_saida = 1 #dimensão da camada de saida = 1 neuronio

"""inserindo manualmente os vetores relativos à camada intermediaria e à saida da rede neural
hidden_layer = [[-0.085,-0.09],[-0.033,-0.08],[-0.074,-0.063],[-0,075,-0,065],[-0,088,-0,075],[-0.077,-0.072]]
output_layer = [[0.082,-0.09,0.064,-0.08,0.084,-0.075,0.099]]"""

#cada neuronio da camada intermediaria tem um peso sináptico associado à entrada e adicionando o peso do bias
camada_oculta = [[random.random() for __ in range(neuronios_entrada + 1)]
                 for __ in range(neuronios_intermediarios)]

#print(hidden_layer)
#neuronio de saida tem um peso sináptico associado a cada neuronio da camada intermediária
#e adicionando o peso do bias
camada_saida = [[random.random() for __ in range(neuronios_intermediarios + 1)]
                for __ in range(neuronios_saida)]
    #a rede inicializa com pesos sinápticos randômicos
rede_neural = [camada_oculta, camada_saida]

for __ in range(300): #numero de ciclos de treinamento
    for x in range(360):
        entrada = seno(x)
        saida_desejada = seno(x)
        for vetor_entrada, vetor_saida in zip(entrada, saida_desejada):
            backpropagation(rede_neural, vetor_entrada, vetor_saida)

#TREINAMENTO DA REDE NEURAL 

#formatação do gráfico
fig,ax = plt.subplots()
ax.set(xlabel='angulo (º)',ylabel='função sen(x)*sen(2x)',title = 'Aproximação funcional')
ax.grid()
t = np.arange(0,360,1)

#teste da rede através de predict()
saida = []
for x in range(360):
    entrada_treinada = seno(x)
    entrada_teste = seno(x)
    for vetor_entrada, vetor_teste in zip(entrada_treinada, entrada_teste):
        sinal_saida = predict(vetor_teste)
        saida.extend(sinal_saida)

entrada = []
for x in range(360):
    entrada += seno(x) #criando o arranjo da função de entrada para o grafico
ax.plot(t, entrada)
ax.plot(t, saida)
plt.show()

print("Camada intermediária", camada_oculta)
print("Camada saida", camada_saida)
