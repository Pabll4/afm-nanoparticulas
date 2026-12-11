# -*- coding: utf-8 -*-
"""
Created on Thu Dec 3 19:12:06 2026

@author: pablo
"""


# importamos las librerias que usaremos

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm, lognorm
from skimage.io import imread
from skimage.measure import label, regionprops
from sklearn.cluster import KMeans


# 1. CARGA DE IMAGEN
carpeta = 'data'
nombre = 'G3_MiN_CFO-2026_004_63nm.tif'  #se puede cambiar el nombre y actuaría sobre otra imagen
ruta = carpeta + '/' + nombre        # direccion de la imagen
escala_nm = 63                  # Fondo de escala en nm (indicado en el nombre)


# Cargamos la imagen en escala de grises (2D) y en float64
im = imread(ruta)

im_float = im.astype(np.float64)
nfil, ncol = im_float.shape


# 2. APLICACIÓN DE K-MEANS:

# Aplicamos K-means para dividir la imagen en 3 clusters segun la intensidad
pixeles = im_float.reshape(-1, 1)  #necesario para aplicar Kmeans sobre una tabla vertical de una sola columna
kmeans = KMeans(n_clusters=3, random_state=0, n_init=10)
labels = kmeans.fit_predict(pixeles)


# Reordenamos los clústeres de menor a mayor intensidad:
# Clúster 0 = fondo oscuro
#Clúster 1 = intensidad media
#Clúster 2 = brillante
centroides = kmeans.cluster_centers_.ravel() #nos devuelve los centroides (valores promedios) de los 3 clusters
ordre = np.argsort(centroides)
centroides_ordenados = centroides[ordre]

labels_noves = np.zeros_like(labels)
for i, i_inicial in enumerate(ordre):
    labels_noves[labels == i_inicial] = i

labels_final = labels_noves.reshape(nfil, ncol)


# 3. CÁLCULO DEL BACKGROUND:

# Unimos Clúster 1 y Clúster 2 para obtener objetos sólidos (sin anillos huecos)
mascara = labels_final > 0

etiquetes = label(mascara, connectivity=2)
regions = regionprops(etiquetes, intensity_image=im_float)

# El background pasa a ser el Clúster 0, así que calculamos su mediana y su incertidumbre (std)
pixeles_fondo = im_float[labels_final == 0]

#calculamos el valor de la mediana del fondo (background), y su error con la desviación estándard
background = np.median(pixeles_fondo)
error_bkg_nm = round(np.std(pixeles_fondo)*escala_nm / 255.0,2) #pasamos de intensidad a nanometros

print(f" \n Valor del background fijo: {background:.1f} ")
print(f"Error estimado del background (std): ±{error_bkg_nm:.2f} nm")



# 4. FILTRADO DE PARTÍCULAS Y CONVERSIÓN A NANÓMETROS
areas = []
alturas = []
centros = []

mascara_saturadas = np.zeros_like(mascara, dtype=bool)
mascara_validas = np.zeros_like(mascara, dtype=bool)

# Descartamos ruido menor a 4 píxeles y aglomerados grandes (> 80 píxeles)
area_min = 5  
area_max = 80 


for r in regions:
    # Caso 1: Objetos saturados (se descartan)
    if r.intensity_max >= 254:
        mascara_saturadas[etiquetes == r.label] = True

    # Caso 2: Objetos no saturados por encima del ruido mínimo
    elif r.area >= area_min:
        altura = (r.intensity_max - background) * escala_nm / 255.0
        areas.append(r.area)
        alturas.append(altura)
        centros.append(r.centroid)

        # Guardamos en la máscara valida los que además cumplen el límite máximo
        if r.area <= area_max:
            mascara_validas[etiquetes == r.label] = True

areas = np.array(areas)
alturas = np.array(alturas)
centros = np.array(centros)

# Figura 1: Todos los puntos (Área vs Altura) antes del filtrado final
plt.figure(figsize=(8, 5))
plt.scatter(areas, alturas, alpha=0.6, s=25)
plt.axvline(area_max, color='orange', linestyle=':', label='Corte área = ' + str(area_max) + ' px')
plt.xscale('log')
plt.xlabel('Área del objeto (píxeles, escala log)')
plt.ylabel('Altura medida (nm)')
plt.title('Todos los objetos no saturados ' )
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# 5. FILTRADO FINAL Y ESTADÍSTICA

# Nos quedamos solo con las partículas que cumplen el límite máximo de área
filtro = areas <= area_max
alturas_validas = alturas[filtro]
centros_validos = centros[filtro]

# Calculamos los resultados finales (fuera de los print)
n_validas = len(alturas_validas)
media = round(np.mean(alturas_validas),2)
desviacion = round(np.std(alturas_validas),2)


fuera = np.sum((alturas_validas < 0.8 * media) | (alturas_validas > 1.2 * media))
pct_fuera = round((fuera / n_validas) * 100, 1)


print("\n--- RESULTADOS FINALES ---")
print("Partículas analizadas (N):", n_validas)
print("Tamaño medio:", media, "±", error_bkg_nm, "nm")
print("Desviación estándar (sigma):", desviacion, "nm")
print("Partículas fuera de media ± 20%:", pct_fuera, "%")

# 6. GRÁFICAS DE RESULTADOS

# Figura 2: Comparación de máscaras
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(im_float, cmap='gray', vmin=0, vmax=255)
plt.title('Original')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(mascara_saturadas, cmap='gray')
plt.title('Descartados (saturados)')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(mascara_validas, cmap='gray')
plt.title('Partículas válidas')
plt.axis('off')

plt.tight_layout()
plt.show()

# Figura 3: Histograma con ajuste Gaussiano y Log-normal
x = np.linspace(np.min(alturas_validas) - 1, np.max(alturas_validas) + 1, 200)
y_gauss = norm.pdf(x, media, desviacion)

shape, loc, scale = lognorm.fit(alturas_validas, floc=0)
y_lognorm = lognorm.pdf(x, shape, loc, scale)

plt.figure(figsize=(8, 5))
plt.hist(alturas_validas, bins=20, density=True, alpha=0.6, color='steelblue', edgecolor='black', label='Datos AFM')
plt.plot(x, y_gauss, 'r--', linewidth=2, label='Gaussiana')
plt.plot(x, y_lognorm, 'g-', linewidth=2, label='Log-normal')
plt.xlabel('Altura de nanopartícula (nm)')
plt.ylabel('Densidad de probabilidad')
plt.title('Distribución de tamaños')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Figura 4: Imagen original con círculos sobre las partículas analizadas
ys = centros_validos[:, 0]  # filas -> eje Y
xs = centros_validos[:, 1]  # columnas -> eje X

plt.figure(figsize=(8, 8))
plt.imshow(im_float, cmap='gray', vmin=0, vmax=255)
plt.scatter(xs, ys, s=45, facecolors='none', edgecolors='lime', linewidths=0.8)
plt.title('Partículas analizadas')
plt.axis('off')
plt.tight_layout()
plt.show()

