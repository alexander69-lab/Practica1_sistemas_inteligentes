import os

# Rutas base
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGES_DIR = os.path.join(BASE_DIR, "images")
MODELS_DIR = os.path.join(BASE_DIR, "models")
LOGS_DIR = os.path.join(BASE_DIR, "logs")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

# Constantes del juego
FPS = 60
VELOCIDAD_MAXIMA = 20
ACELERACION = 0.1
VELOCIDAD_ROTACION = 0.75
DISTANCIA_MAX_SENSOR = 400
FRICCION = ACELERACION / 2
POS_X_INICIAL = 100
POS_Y_INICIAL = 165

# Valores lógicos de la matriz 2D
CELDA_CARRIL = 0
CELDA_VALLA = 1
CELDA_META = 2

# Colores de ENTRADA (Lo que se lee de la imagen .png original)
COLOR_IMG_VALLA = (255, 0, 0)
COLOR_IMG_CARRIL = (255, 255, 255)
COLOR_IMG_META = (0, 255, 0)

# Colores de SALIDA (Cómo se mostrarán en la ventana de Pygame)
COLOR_VIS_CARRIL = (100, 100, 100)
COLOR_VIS_META = (255, 255, 5)
COLOR_VIS_VALLA_REINICIO = (200, 50, 50)  # Rojo oscuro si reinicia al chocar
COLOR_VIS_VALLA_BARRERA = (50, 50, 200)   # Azul oscuro si actúa como muro de goma

# Colores coches
COLOR_COCHE1 = (0, 0, 255)   # Azul
COLOR_COCHE2 = (255, 0, 255) # Magenta
COLOR_SENSORES = (0, 255, 255) # Cian para los sensores

# Colores laser
COLOR_LASER_VALLA = (0, 200, 255) # Azul para láseres que impactan en valla
COLOR_LASER_META = (50, 255, 50)   # Verde para láseres que impactan en meta