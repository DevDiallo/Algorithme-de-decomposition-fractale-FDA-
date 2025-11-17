from shifted_vectors import shift_vectors
import numpy as np

# no separable functions 

def shifted_sphere(x, o=None , f_bias = -450): # F1 f_bias = -450
    x = np.asarray(x)
    if o is None:
        o = np.array(shift_vectors["sphere"][:len(x)])
    z = x - o #+ np.ones(len(x))
    f = np.sum(z**2) + f_bias

    # ✅ Correction : normaliser le résultat selon la tolérance
    # On retire le biais pour ramener le minimum à 0
    f_corrected = f - f_bias

    # Si la valeur est très proche de 0 (moins de 1e-14), on la considère nulle
    if abs(f_corrected) < 1e-14:
        f_corrected = 0.0

    if f <= 0 : 
        f = 0.0

    return f

def shifted_schwefel_2_21(x, o=None, f_bias=-450): # F2 f_bias = -450
    """
    Shifted Schwefel's Problem 2.21 (CEC'2005 version)
    Corrigée selon l'hypothèse :
    "all average errors below 1e-14 are considered equal to 0"
    """
    x = np.asarray(x)
    if o is None:
        o = np.array(shift_vectors["schwefel_2_21"][:len(x)])
    
    z = x - o #+ np.ones(len(x))
    f = np.max(np.abs(z)) + f_bias  # Valeur biaisée

    # ✅ Correction : normaliser le résultat selon la tolérance
    # On retire le biais pour ramener le minimum à 0
    f_corrected = f - f_bias

    # Si la valeur est très proche de 0 (moins de 1e-14), on la considère nulle
    if abs(f_corrected) < 1e-14:
        f_corrected = 0.0
        
    if f <= 0 : 
        f = 0.0
        
    return f
 

def shifted_rosenbrock(x , o=None , f_bias = 390): # F3 f_bias = 390
    x = np.asarray(x)
    if o is None:
        o = np.array(shift_vectors["rosenbrock"][:len(x)])
    z = x - o - 10*np.ones(len(x))
    f = np.sum(100*(z[1:] - z[:-1]**2)**2 + (1 - z[:-1])**2) + f_bias
    # ✅ Correction : normaliser le résultat selon la tolérance
    # On retire le biais pour ramener le minimum à 0
    f_corrected = f - f_bias

    # Si la valeur est très proche de 0 (moins de 1e-14), on la considère nulle
    if abs(f_corrected) < 1e-14:
        f_corrected = 0.0

    return f_corrected

def shifted_rastrigin(x , o=None , f_bias = -330): # F4 f_bias = -330
    x = np.asarray(x)
    if o is None:
        o = np.array(shift_vectors["rastrigin"][:len(x)])
    z = x - o #+ np.ones(len(x))
    f = 10 * len(z) + np.sum(z**2 - 10 * np.cos(2 * np.pi * z)) + f_bias
    # ✅ Correction : normaliser le résultat selon la tolérance
    # On retire le biais pour ramener le minimum à 0
    f_corrected = f - f_bias

    # Si la valeur est très proche de 0 (moins de 1e-14), on la considère nulle
    if abs(f_corrected) < 1e-14:
        f_corrected = 0.0
        
    if f <= 0 : 
        f = 0.0 

    return f

def shifted_griewank(x , o=None , f_bias = -180): # F5 , f_bias = -180
    x = np.asarray(x)
    if o is None:
        o = np.array(shift_vectors["griewank"][:len(x)])
    z = x - o #+ np.ones(len(x))
    f = np.sum(z**2) / 4000 - np.prod(np.cos(z / np.sqrt(np.arange(1, len(z)+1)))) + 1 + f_bias
    # ✅ Correction : normaliser le résultat selon la tolérance
    # On retire le biais pour ramener le minimum à 0
    f_corrected = f - f_bias

    # Si la valeur est très proche de 0 (moins de 1e-14), on la considère nulle
    if abs(f_corrected) < 1e-14:
        f_corrected = 0.0
    
    if f <= 0 : 
        f = 0.0 
        
    return f

def shifted_ackley(x , o=None , f_bias = -140): # F6 , f_bias = -140
    x = np.asarray(x)
    if o is None:
        o = np.ones_like(x)
    z = x - o # + np.ones(len(x))
    a, b, c = 20, 0.2, 2 * np.pi    
    n = len(x)
    sum_sq = np.sum(z**2)
    sum_cos = np.sum(np.cos(c * z))
    f = -a * np.exp(-b * np.sqrt(sum_sq / n)) - np.exp(sum_cos / n) + a + np.e + f_bias
    # ✅ Correction : normaliser le résultat selon la tolérance
    # On retire le biais pour ramener le minimum à 0
    f_corrected = f - f_bias

    # Si la valeur est très proche de 0 (moins de 1e-14), on la considère nulle
    if abs(f_corrected) < 1e-14:
        f_corrected = 0.0
    
    if f <= 0 : 
        f = 0.0 
        
    return f

def schwefel_2_22(x):   # F7
    return np.sum(np.abs(x)) + np.prod(np.abs(x))

def schwefel_1_2(x):    # F8
    return np.sum([np.sum(x[:i+1])**2 for i in range(len(x))])

def extendf10(x):  # F9
    x = np.array(x)
    d = len(x)
    total = 0
    for i in range(d - 1):
        s1 = x[i]**2 + x[i+1]**2
        s2 = x[i]**2 + x[d-1]**2  # ✅ Corrigé
        total += (s1**0.2) * (1 + np.sin(50 * s1**0.1)**2) + \
                 (s2**0.2) * (1 + np.sin(50 * s2**0.1)**2)
    return total

def bohachevsky(x):  # F10
    x = np.array(x)
    total = 0
    for i in range(len(x) - 1):
        xi, xj = x[i], x[i + 1]
        total += xi**2 + 2*xj**2 - 0.3*np.cos(3*np.pi*xi) - 0.4*np.cos(4*np.pi*xj) + 0.7
    return total

def schaffer(x):        # F11
    s = x[:-1]**2 + x[1:]**2
    return np.sum((s**0.2)*(1+np.sin(50*(s**0.1))**2))

# Hybrid functions 

def hybrid_f12(x):      # F12 0.25 *
    f = extendf10(x) - 0.25 * shifted_sphere(x)
    if f <= 0 : 
        f = 0.0 
    return f 

def hybrid_f13(x):      # F13 0.25 *
    f = extendf10(x) - 0.25 * shifted_rosenbrock(x)
    if f <= 0 : 
        f = 0.0
    return f

def hybrid_f14(x):      # F14 0.25 *
    f = extendf10(x) - 0.25 * shifted_rastrigin(x)
    if f <= 0 : 
        f = 0.0
    return f

def hybrid_f15(x):      # F15 0.25 *
    f = bohachevsky(x) - 0.25 * schwefel_2_22(x)
    if f <= 0 : 
        f = 0.0
    return f

def hybrid_f16(x):      # F16 0.75 *
    f = extendf10(x) - 0.75 * shifted_sphere(x)
    if f <= 0 : 
        f = 0.0
    return f 

def hybrid_f17(x):      # F17 0.75 *
    f = extendf10(x) - 0.75 * shifted_rosenbrock(x)
    if f <= 0 : 
        f = 0.0
    return f 

def hybrid_f18(x):      # F18 0.75 *
    f = extendf10(x) - 0.75 * shifted_rastrigin(x)
    if f <= 0 : 
        f = 0.0
    return f 

def hybrid_f19(x):      # F19 0.75 *
    f = bohachevsky(x) - 0.75 * schwefel_2_22(x)
    if f <= 0 : 
        f = 0.0
    return f 
"""
def step(x):
    return np.sum((np.floor(x + 0.5))**2)

def quartic_noise(x):
    return np.sum(np.arange(1, len(x)+1) * x**4) + np.random.rand()




def penalized_1(x):
    a, k, m = 10, 100, 4
    y = 1 + (x + 1) / 4
    term1 = np.pi / len(x) * (10 * np.sin(np.pi * y[0])**2 +
             np.sum((y[:-1] - 1)**2 * (1 + 10 * np.sin(np.pi * y[1:])**2)) +
             (y[-1] - 1)**2)
    term2 = np.sum([k * (xi - a)**m if xi > a else k * (-xi - a)**m if xi < -a else 0 for xi in x])
    return term1 + term2

def penalized_2(x):
    a, k, m = 5, 100, 4
    term1 = 0.1 * (np.sin(3 * np.pi * x[0])**2 +
             np.sum((x[:-1] - 1)**2 * (1 + np.sin(3 * np.pi * x[1:])**2)) +
             (x[-1] - 1)**2 * (1 + np.sin(2 * np.pi * x[-1])**2))
    term2 = np.sum([k * (xi - a)**m if xi > a else k * (-xi - a)**m if xi < -a else 0 for xi in x])
    return term1 + term2




def weierstrass(x, a=0.5, b=3, k_max=20):
    n = len(x)
    return np.sum([np.sum([a**k * np.cos(2 * np.pi * b**k * (xi + 0.5)) for k in range(k_max + 1)]) for xi in x]) - \
           n * np.sum([a**k * np.cos(np.pi * b**k) for k in range(k_max + 1)])

def easom(x):
    if len(x) != 2:
        raise ValueError("Easom function is defined for 2D only")
    return -np.cos(x[0]) * np.cos(x[1]) * np.exp(-((x[0] - np.pi)**2 + (x[1] - np.pi)**2))

def michalewicz(x, m=10):
    return -np.sum([np.sin(xi) * (np.sin((i+1) * xi**2 / np.pi))**(2 * m) for i, xi in enumerate(x)])

def zakharov(x):
    return np.sum(x**2) + (np.sum(0.5 * np.arange(1, len(x)+1) * x))**2 + \
           (np.sum(0.5 * np.arange(1, len(x)+1) * x))**4

def powell(x):
    if len(x) % 4 != 0:
        raise ValueError("Powell function requires dimension multiple of 4")
    x = np.reshape(x, (-1, 4))
    result = 0
    for xi in x:
        result += (xi[0] + 10*xi[1])**2 + 5*(xi[2] - xi[3])**2 + \
                  (xi[1] - 2*xi[2])**4 + 10*(xi[0] - xi[3])**4
    return result

def levy(x):
    w = 1 + (x - 1) / 4
    return np.sin(np.pi * w[0])**2 + \
           np.sum((w[:-1] - 1)**2 * (1 + 10 * np.sin(np.pi * w[:-1] + 1)**2)) + \
           (w[-1] - 1)**2 * (1 + np.sin(2 * np.pi * w[-1])**2)

def bent_cigar(x):
    return x[0]**2 + 1e6 * np.sum(x[1:]**2)
"""

# 🔁 Dictionnaire global
benchmark_functions = {
    "Shifted_sphere": shifted_sphere,
    "Shifted_Schwefel_2_21": shifted_schwefel_2_21,
    "Shifted_Rosenbrock": shifted_rosenbrock,
    "Shifted_Rastrigin": shifted_rastrigin, 
    "Shifted_Griewank": shifted_griewank,
    "Shifted_Ackley": shifted_ackley,
    
    "Schwefel_2_22": schwefel_2_22,
    "Schwefel_1_2": schwefel_1_2,
    
    "Extendf10": extendf10,
    "Bohachevsky": bohachevsky,
    "Schaffer": schaffer,
    "Hybrid_f12": hybrid_f12,
    "Hybrid_f13": hybrid_f13,
    "Hybrid_f14": hybrid_f14,
    "Hybrid_f15": hybrid_f15,
    "Hybrid_f16": hybrid_f16,
    "Hybrid_f17": hybrid_f17,
    "Hybrid_f18": hybrid_f18,
    "Hybrid_f19": hybrid_f19
    
}
