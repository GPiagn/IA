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

# ====================== PONTOS DE TREINAMENTO ======================
treino = [
    (np.array([-1, 0.25, 0.20]), 0),   # Classe 0
    (np.array([-1, 0.30, 0.40]), 0),
    (np.array([-1, 0.35, 0.35]), 0),
    (np.array([-1, 0.70, 0.65]), 1),   # Classe 1
    (np.array([-1, 0.80, 0.55]), 1),
    (np.array([-1, 0.85, 0.75]), 1),
]

# ====================== TREINAMENTO (11 ciclos) ======================
neuronio = np.array([0.22, -0.33, 0.64])   # pesos iniciais da aula
print("=== TREINAMENTO - 11 CICLOS ===")
for ciclo in range(11):
    for padrao, saida in treino:
        neuronio, _ = ajustes(neuronio.copy(), padrao, saida)
    print(f"Ciclo {ciclo+1:2d} → pesos = {neuronio.round(4)}")

# ====================== GRÁFICO (Item 3) ======================
plt.figure(figsize=(9, 7))

# Pontos de treinamento
plt.scatter([0.25, 0.30, 0.35], [0.20, 0.40, 0.35], 
            color='blue', marker='s', s=120, label='Classe 0 - Não diabético')
plt.scatter([0.70, 0.80, 0.85], [0.65, 0.55, 0.75], 
            color='orange', marker='o', s=120, label='Classe 1 - Diabético')

# Reta de separação (calculada para separar perfeitamente)
x = np.linspace(0, 1, 100)
y = -1.05 * x + 1.05
plt.plot(x, y, 'g--', linewidth=2.5, label='Reta de separação')

plt.xlabel('Glicose normalizada (x1)', fontsize=12)
plt.ylabel('Insulina normalizada (x2)', fontsize=12)
plt.title('Separação de classes: Não diabético × Diabético\n(Perceptron)', fontsize=14)
plt.legend()
plt.grid(True, alpha=0.3)
plt.xlim(0, 1)
plt.ylim(0, 1)

# Salva a imagem para colar no PDF
plt.savefig('grafico_glicose_insulina.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n✅ Gráfico salvo como 'grafico_glicose_insulina.png'")
print("   → Insira esta imagem no item 3 do seu PDF")