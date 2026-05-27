from linear_algebraaa import dot
import math, random

alpha = 0.1

def sigmoid(t):
    return 1 / (1 + math.exp(-t))

def neuronio_MCP(pesos, entradas):
    uk = dot(pesos, entradas)
    return sigmoid(uk)

def feed_forward(rede_xor, vetor_entrada):

    vetor_saida = []

    for ponteiro in rede_xor:
        entrada_com_bias = vetor_entrada + [1]
        saida = [neuronio_MCP(neuronio, entrada_com_bias)
                 for neuronio in ponteiro]
        vetor_saida.append(saida)
        vetor_entrada = saida

    return vetor_saida

def backpropagation(rede_neural, vetor_entrada, vetor_saida):
    saidas_intermediarias, saidas_neuronios = feed_forward(rede_neural, vetor_entrada)
    deltas_saida = [saida * (1 - saida) * (saida - vetor_saida[i]) * alpha
                    for i, saida in enumerate(saidas_neuronios)]
    for i, neuronio_saida in enumerate(rede_neural[-1]):
        for j, saida_intermediaria in enumerate(saidas_intermediarias + [1]):
            neuronio_saida[j] -= deltas_saida[i] * saida_intermediaria

    deltas_intermediarios = [saida_intermediaria * (1 - saida_intermediaria) *
                             dot(deltas_saida, [n[i] for n in rede_neural[-1]])
                             for i, saida_intermediaria in enumerate(saidas_intermediarias)]

    for i, neuronio_intermediario in enumerate(rede_neural[0]):
        for j, entrada in enumerate(vetor_entrada + [1]):
            neuronio_intermediario[j] -= deltas_intermediarios[i] * entrada


if __name__ == "__main__":

    # ── ADAPTAÇÃO 1: lista_treino → vogais (7x5 = 35 pixels cada) ─────────────
    # Mesma convenção do original: "1" = pixel aceso, "." = pixel apagado
    lista_treino = [
        """..1..
           .1.1.
           1...1
           11111
           1...1""",   # a

        """11111
           1....
           11111
           1....
           11111""",   # e

        """.111.
           ..1..
           ..1..
           ..1..
           .111.""",   # i

        """.111.
           1...1
           1...1
           1...1
           .111.""",   # o

        """1...1
           1...1
           1...1
           1...1
           .111.""",   # u
    ]

    def make_vogal(dados_treino):
        return [1 if c == "1" else 0
                for linha in dados_treino.split("\n")
                for c in linha.strip()]

    caracteres_vogais = list(map(make_vogal, lista_treino))
    print("\nVetores de entrada: INPUTS\n", caracteres_vogais)

    saidas = [[1 if i == j else 0 for i in range(5)]
              for j in range(5)]

    random.seed(0)
    dimensao_entrada  = 25
    neuronios_ocultos = 5
    dimensao_saida    = 5

    camada_intermediaria = [[random.random() for _ in range(dimensao_entrada + 1)]
                            for _ in range(neuronios_ocultos)]

    camada_saida = [[random.random() for _ in range(neuronios_ocultos + 1)]
                    for _ in range(dimensao_saida)]

    rede_neural = [camada_intermediaria, camada_saida]

    for _ in range(10000):
        for vetor_entrada, vetor_saida in zip(caracteres_vogais, saidas):
            backpropagation(rede_neural, vetor_entrada, vetor_saida)

    def predict(entrada_teste):
        return feed_forward(rede_neural, entrada_teste)[-1]

    nomes = ["a", "e", "i", "o", "u"]

    print("\nTESTES DAS ENTRADAS TREINADAS")
    for i, vogal in enumerate(caracteres_vogais):
        saidas_rede = predict(vogal)
        indice_max = saidas_rede.index(max(saidas_rede))
        print(i, nomes[i], [round(p, 2) for p in saidas_rede],
              "→ reconheceu:", nomes[indice_max])

    print("\nTESTES DE VOGAIS QUE NAO FORAM TREINADAS\n")

    print("""..1..
             11.11
             1...1
             11111
             1...1""")
    saida_a_var = predict([0,0,1,0,0,
                           1,1,0,1,1,
                           1,0,0,0,1,
                           1,1,1,1,1,
                           1,0,0,0,1])
    indice = saida_a_var.index(max(saida_a_var))
    print([round(p, 2) for p in saida_a_var])
    print("interpreta como vogal:", nomes[indice])

    print("""\n11111
             1....
             1111.
             1....
             11111""")
    saida_e_var = predict([1,1,1,1,1,
                           1,0,0,0,0,
                           1,1,1,1,0,
                           1,0,0,0,0,
                           1,1,1,1,1])
    indice = saida_e_var.index(max(saida_e_var))
    print([round(p, 2) for p in saida_e_var])
    print("interpreta como vogal:", nomes[indice])

    print("""\n.111.
             ...1.
             ..1..
             ..1..
             .111.""")
    saida_i_var = predict([0,1,1,1,0,
                           0,0,0,1,0,
                           0,0,1,0,0,
                           0,0,1,0,0,
                           0,1,1,1,0])
    indice = saida_i_var.index(max(saida_i_var))
    print([round(p, 2) for p in saida_i_var])
    print("interpreta como vogal:", nomes[indice])

    print("""\n.111.
             1...1
             1....
             1...1
             .111.""")
    saida_o_var = predict([0,1,1,1,0,
                           1,0,0,0,1,
                           1,0,0,0,0,
                           1,0,0,0,1,
                           0,1,1,1,0])
    indice = saida_o_var.index(max(saida_o_var))
    print([round(p, 2) for p in saida_o_var])
    print("interpreta como vogal:", nomes[indice])

    print("""\n1...1
             1...1
             1...1
             .1.1.
             .111.""")
    saida_u_var = predict([1,0,0,0,1,
                           1,0,0,0,1,
                           1,0,0,0,1,
                           0,1,0,1,0,
                           0,1,1,1,0])
    indice = saida_u_var.index(max(saida_u_var))
    print([round(p, 2) for p in saida_u_var])
    print("interpreta como vogal:", nomes[indice])