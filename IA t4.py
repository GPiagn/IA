import numpy as np
import matplotlib.pyplot as plt

# ====================== FUNÇÕES DO PERCEPTRON ======================
def degrau(x):
    return 1 if x >= 0 else 0

def saida_perceptron(pesos, entradas):
    return degrau(np.dot(pesos, entradas))

def ajustes(sinapses, entradas, saida_desejada):
    taxa = 0.08
    saida = saida_perceptron(sinapses, entradas)
    erro = saida_desejada - saida
    for j in range(3):
        sinapses[j] = sinapses[j] + taxa * erro * entradas[j]
    return sinapses, saida

# ====================== ITEM 4 - 20 PONTOS DE TREINAMENTO ======================
# Dados normalizados entre 0 e 1
# x1 = Glicose (mg/dL)    x2 = Insulina (µU/mL)

# Classe 0 = Não diabético (10 pontos)
padroes_0 = [
    np.array([-1, 0.22, 0.18]), 
    np.array([-1, 0.28, 0.25]), 
    np.array([-1, 0.31, 0.35]),
    np.array([-1, 0.35, 0.28]), 
    np.array([-1, 0.39, 0.42]), 
    np.array([-1, 0.24, 0.30]),
    np.array([-1, 0.33, 0.22]), 
    np.array([-1, 0.27, 0.38]), 
    np.array([-1, 0.40, 0.19]),
    np.array([-1, 0.29, 0.33])
]

# Classe 1 = Diabético (10 pontos)
padroes_1 = [
    np.array([-1, 0.68, 0.62]), 
    np.array([-1, 0.75, 0.70]), 
    np.array([-1, 0.82, 0.58]),
    np.array([-1, 0.71, 0.78]), 
    np.array([-1, 0.88, 0.65]), 
    np.array([-1, 0.79, 0.72]),
    np.array([-1, 0.66, 0.80]), 
    np.array([-1, 0.85, 0.55]), 
    np.array([-1, 0.73, 0.68]),
    np.array([-1, 0.90, 0.75])
]
saida0 = 0
saida1 = 1

# ====================== TREINAMENTO (11 ciclos) ======================
neuronio = np.array([0.22, -0.33, 0.64])   # pesos iniciais da aula

print("=== TREINAMENTO DO PERCEPTRON (11 CICLOS) ===")
for ciclo in range(11):
    for p in padroes_0:
        neuronio, _ = ajustes(neuronio.copy(), p, saida0)
    for p in padroes_1:
        neuronio, _ = ajustes(neuronio.copy(), p, saida1)
    print(f"Ciclo {ciclo+1:2d} → pesos = {neuronio.round(4)}")

print("\nTreinamento finalizado!")

# ====================== ITEM 5 - TESTE DE GENERALIZAÇÃO ======================
print("\n=== TESTE DE GENERALIZAÇÃO ===\n")

testes = [
    (np.array([-1, 0.28, 0.38]), 0),   # Classe 0
    (np.array([-1, 0.32, 0.45]), 0),
    (np.array([-1, 0.22, 0.25]), 0),
    (np.array([-1, 0.75, 0.70]), 1),   # Classe 1
    (np.array([-1, 0.82, 0.48]), 1),
    (np.array([-1, 0.88, 0.80]), 1)
]

for i, (padrao, esperado) in enumerate(testes, 1):
    _, saida = ajustes(neuronio.copy(), padrao, esperado)
    print(f"Padrão teste {i} → esperado = {esperado} | obtido = {saida}")

# ====================== GRÁFICO (para itens 3 e 5) ======================
plt.figure(figsize=(9, 7))

# Pontos de treinamento
x0 = [0.22, 0.28, 0.31, 0.35, 0.39, 0.24, 0.33, 0.27, 0.40, 0.29]
y0 = [0.18, 0.25, 0.35, 0.28, 0.42, 0.30, 0.22, 0.38, 0.19, 0.33]
x1 = [0.68, 0.75, 0.82, 0.71, 0.88, 0.79, 0.66, 0.85, 0.73, 0.90]
y1 = [0.62, 0.70, 0.58, 0.78, 0.65, 0.72, 0.80, 0.55, 0.68, 0.75]

plt.scatter(x0, y0, color='blue', marker='s', s=100, label='Classe 0 - Não diabético (treino)')
plt.scatter(x1, y1, color='orange', marker='o', s=100, label='Classe 1 - Diabético (treino)')

# Pontos de teste
plt.scatter([0.28, 0.32, 0.22], [0.38, 0.45, 0.25], color='cyan', marker='s', s=80, label='Teste Classe 0')
plt.scatter([0.75, 0.82, 0.88], [0.70, 0.48, 0.80], color='magenta', marker='o', s=80, label='Teste Classe 1')

# Reta de separação
x = np.linspace(0, 1, 100)
y = -1.05 * x + 1.05
plt.plot(x, y, 'g--', linewidth=2.5, label='Reta de separação')

plt.xlabel('Glicose normalizada (x1)')
plt.ylabel('Insulina normalizada (x2)')
plt.title('Separação de classes: Não diabético × Diabético (Perceptron)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.xlim(0, 1)
plt.ylim(0, 1)
plt.savefig('grafico_glicose_insulina.png', dpi=300)
plt.show()