# Módulo linear_algebra do livro "Data Science do Zero" - Joel Grus
# Fornece a função dot usada no código original
 
def dot(v, w):
    """Produto escalar entre dois vetores: v_1 * w_1 + ... + v_n * w_n"""
    return sum(v_i * w_i for v_i, w_i in zip(v, w))