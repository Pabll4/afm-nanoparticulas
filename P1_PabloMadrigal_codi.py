# -*- coding: utf-8 -*-
import numpy as np
import matplotlib.pyplot as plt
from skimage.io import imread
from skimage.measure import label, regionprops
from sklearn.cluster import KMeans

# =========================================================================
# 1. CONFIGURACIÓN Y CARGA DE IMAGEN
# =========================================================================
ruta = 'G3_MiN_CFO-2026_004_63nm.tif'  # Cambia el nombre si pruebas otra imagen
escala_nm = 63.0                       # Fondo de escala en nm (del nombre del archivo)

im = imread(ruta)

im_float = im.astype(np.float64)
nfil, ncol = im_float.shape

# =========================================================================
# 2. SEGMENTACIÓN CON K-MEANS (3 CLÚSTERES)
# =========================================================================
pixeles = im_float.reshape(-1, 1)
kmeans = KMeans(n_clusters=3, random_state=0, n_init=10)
labels = kmeans.fit_predict(pixeles)

# Reordenamos los clústeres de menor a mayor intensidad (0=fondo, 1=medio, 2=brillante)
centroides = kmeans.cluster_centers_.ravel()
ordre = np.argsort(centroides)

labels_noves = np.zeros_like(labels)
for i, i_inicial in enumerate(ordre):
    labels_noves[labels == i_inicial] = i

labels_final = labels_noves.reshape(nfil, ncol)

print("Centroides ordenados (en cuentas de gris 0-255):")
for i, idx in enumerate(ordre):
    print(f"  Clúster {i}: {centroides[idx]:.1f} cuentas")

# =========================================================================
# 3. SEPARACIÓN DE OBJETOS SÓLIDOS Y FILTRADO DE SATURADOS
# =========================================================================
# Unimos Clúster 1 + Clúster 2 para tener objetos sólidos sin anillos huecos
mascara_objetos = labels_final > 0

# Etiquetamos cada objeto conectado
etiquetes = label(mascara_objetos, connectivity=2)
regions = regionprops(etiquetes, intensity_image=im_float)

# =========================================================================
# 4. CÁLCULO DE BACKGROUND FIJO Y ALTURAS EN NM
# =========================================================================
# Usamos el Clúster 0 (fondo) para calcular el BKG fijo y su incertidumbre
pixeles_fondo = im_float[labels_final == 0]
i_bkg = np.median(pixeles_fondo)
error_bkg_nm = np.std(pixeles_fondo) * escala_nm / 255.0

print(f"\nBKG fijo (mediana Clúster 0): {i_bkg:.1f} cuentas")
print(f"Error estimado del BKG (std): ±{error_bkg_nm:.2f} nm")

# Medimos todos los objetos no saturados (descartando ruido de 1-4 píxeles)
areas = []
alturas_nm = []
mascara_saturadas = np.zeros_like(mascara_objetos, dtype=bool)
mascara_validas = np.zeros_like(mascara_objetos, dtype=bool)

area_min_ruido = 5 # Mínimo de píxeles para no contar ruido puntual

for r in regions:
    if r.intensity_max >= 254:
        mascara_saturadas[etiquetes == r.label] = True
    elif r.area >= area_min_ruido:
        mascara_validas[etiquetes == r.label] = True
        altura = (r.intensity_max - i_bkg) * escala_nm / 255.0
        areas.append(r.area)
        alturas_nm.append(altura)

areas = np.array(areas)
alturas_nm = np.array(alturas_nm)

print(f"\nTotal objetos no saturados (área >= {area_min_ruido} px): {len(areas)}")
if np.any(areas < 80):
    print(f"  - Altura media si área < 100 px:  {np.mean(alturas_nm[areas < 80]):.1f} nm (N={np.sum(areas < 80)})")
if np.any(areas >= 80):
    print(f"  - Altura media si área >= 100 px: {np.mean(alturas_nm[areas >= 80]):.1f} nm (N={np.sum(areas >= 80)})")


from scipy.stats import norm, lognorm

# =========================================================================
# 4. FILTRADO FINAL (5 <= área <= 80 px) Y MEDIDA DE ALTURAS
# =========================================================================
area_min = 3
area_max = 80

alturas_validas = []
centros_validos = []  # Guardamos (fila, columna) para dibujar los círculos

for r in regions:
    if r.intensity_max < 254 and (area_min <= r.area <= area_max):
        altura = (r.intensity_max - i_bkg) * escala_nm / 255.0
        alturas_validas.append(altura)
        centros_validos.append(r.centroid)

alturas_validas = np.array(alturas_validas)

# Estadística básica
media = np.mean(alturas_validas)
std = np.std(alturas_validas)
cv = (std / media) * 100  # Coeficiente de variación (%)

# Porcentaje de partículas fuera de media ± 20%
fuera_rango = np.sum((alturas_validas < 0.8 * media) | (alturas_validas > 1.2 * media))
pct_fuera = (fuera_rango / len(alturas_validas)) * 100

print(f"\n--- RESULTADOS FINALES ({ruta}) ---")
print(f"Partículas analizadas (N): {len(alturas_validas)}")
print(f"Tamaño medio: {media:.2f} ± {error_bkg_nm:.2f} nm (error BKG)")
print(f"Desviación estándar (sigma): {std:.2f} nm (CV = {cv:.1f}%)")
print(f"Partículas fuera de media ± 20%: {pct_fuera:.1f}%")

# =========================================================================
# 5. HISTOGRAMA CON AJUSTE GAUSSIANO Y LOG-NORMAL
# =========================================================================
plt.figure(figsize=(8, 5))

# Histograma normalizado (density=True para poder superponer las curvas de ajuste)
plt.hist(alturas_validas, bins=20, density=True, alpha=0.6, color='steelblue', edgecolor='black', label='Datos AFM')

x = np.linspace(min(alturas_validas) - 1, max(alturas_validas) + 1, 200)

# Ajuste Gaussiano
plt.plot(x, norm.pdf(x, media, std), 'r--', linewidth=2, label=f'Gaussiana ($\mu$={media:.2f}, $\sigma$={std:.2f} nm)')

# Ajuste Log-normal
shape, loc, scale = lognorm.fit(alturas_validas, floc=0)
plt.plot(x, lognorm.pdf(x, shape, loc, scale), 'g-', linewidth=2, label='Log-normal')

plt.xlabel('Tamaño / Altura de nanopartícula (nm)')
plt.ylabel('Densidad de probabilidad')
plt.title(f'Distribución de tamaños (N = {len(alturas_validas)})')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# =========================================================================
# 6. MARCAR LAS PARTÍCULAS ANALIZADAS SOBRE LA IMAGEN ORIGINAL
# =========================================================================
plt.figure(figsize=(8, 8))
plt.imshow(im_float, cmap='gray', vmin=0, vmax=255)

# Extraemos coordenadas (y = fila, x = columna)
ys = [c[0] for c in centros_validos]
xs = [c[1] for c in centros_validos]

# Dibujamos círculos huecos verdes sobre cada partícula analizada
plt.scatter(xs, ys, s=45, facecolors='none', edgecolors='lime', linewidths=0.8)

plt.title(f'Partículas analizadas (N = {len(alturas_validas)}) - {ruta}')
plt.axis('off')
plt.tight_layout()
plt.show()
# =========================================================================
# 5. VISUALIZACIÓN
# =========================================================================
# Figura 1: Máscaras de segmentación
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(im_float, cmap='gray', vmin=0, vmax=255)
plt.title('Original AFM')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(mascara_saturadas, cmap='gray')
plt.title('Descartados (Saturados I_max >= 254)')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(mascara_validas, cmap='gray')
plt.title(f'Objetos medidos (área >= {area_min_ruido} px)')
plt.axis('off')

plt.tight_layout()
plt.show()

# Figura 2: Relación Área vs Altura para ver dónde están las NP individuales (~8 nm)
plt.figure(figsize=(8, 5))
plt.scatter(areas, alturas_nm, alpha=0.6, s=25)
plt.axhline(8.0, color='red', linestyle='--', label='Referencia papers (~8 nm)')
plt.axvline(80, color='orange', linestyle=':', label='Corte área = 200 px')
plt.xscale('log')
plt.xlabel('Área del objeto (píxeles, escala log)')
plt.ylabel('Altura medida (nm)')
plt.title(f'Área vs Altura física ({ruta})')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()