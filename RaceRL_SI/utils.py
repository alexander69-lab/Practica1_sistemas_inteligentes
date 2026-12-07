
import os
import pygame
from config import IMAGES_DIR, LOGS_DIR, COLOR_VIS_CARRIL

# ==========================================
# CARGA DE MAPAS
# ==========================================
def cargar_todas_las_pistas():
    pistas_cargadas = []
    contador = 1
    while True:
        nombre_archivo = os.path.join(IMAGES_DIR, f"track_{contador}.png")
        try:
            imagen = pygame.image.load(nombre_archivo)
            pistas_cargadas.append(imagen)
            contador += 1
        except:
            break
    
    if not pistas_cargadas:
        sup = pygame.Surface((800, 600))
        sup.fill(COLOR_VIS_CARRIL)
        pistas_cargadas.append(sup)
        
    return pistas_cargadas

# ==========================================
# SISTEMA DE LOGS
# ==========================================
def obtener_nombre_log():
    base_nombre = "logs"
    extension = ".txt"
    ruta_log = os.path.join(LOGS_DIR, base_nombre + extension)
    contador = 1
    while os.path.exists(ruta_log):
        ruta_log = os.path.join(LOGS_DIR, f"{base_nombre}_{contador}{extension}")
        contador += 1
    return ruta_log

def registrar_log(ruta_log, mensaje):
    with open(ruta_log, "a", encoding="utf-8") as f:
        f.write(mensaje + "\n")
    print(mensaje)