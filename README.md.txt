Deep Weapon: Sistema de Detección de Armas con IA 🚨
Deep Weapon es una solución de visión artificial de alto rendimiento diseñada para la seguridad proactiva. Utiliza redes neuronales profundas para identificar y clasificar armas (cuchillos, pistolas y armas largas) en tiempo real, ofreciendo una interfaz de usuario avanzada (HUD) de grado profesional.
🧠 Características Técnicas
•Arquitectura: Basado en MobileNet, optimizado para alta velocidad de procesamiento y baja latencia.
•Modelo: Inferencia mediante TensorFlow/Keras (.h5).
•Interfaz HUD: Renderizado dinámico con OpenCV que incluye:
oGráficos de historial de confianza en vivo.
oBarras de progreso y niveles de alerta (Verde/Amarillo/Rojo).
oContador de FPS y estadísticas de sesión.
🛠️ Tecnologías Utilizadas
•Python 3.x
•TensorFlow / Keras (Deep Learning)
•OpenCV (Procesamiento de imagen y UI)
•NumPy (Gestión de matrices)
🚀 Instalación y Uso
1. Clonar el repositorio
   git clone https://github.com/TU_USUARIO/Deep-Weapon.git
   cd Deep-Weapon
2. Instalar dependencias
Asegúrate de tener instaladas las bibliotecas necesarias:
   pip install opencv-python tensorflow numpy
3. Preparar el modelo
Coloca tu archivo de modelo entrenado modelo_armas_mobilenet.h5 en la raíz del proyecto.
4. Ejecutar el sistema (Usa Visual Code)
   python deep_weapon.py
🎮 Controles del Sistema (Hotkeys)
Durante la ejecución, puedes interactuar con el sistema mediante el teclado:
Tecla	Acción
q	Salir del programa.
r	Reiniciar estadísticas y gráficos.
1	Umbral de confianza al 50% (Bajo).
2	Umbral de confianza al 70% (Medio).
3	Umbral de confianza al 90% (Recomendado).
4	Umbral de confianza al 95% (Máximo).
+ / -	Ajustar umbral manualmente en pasos de 5%.
📊 Niveles de Alerta
•	✅ Área Segura: No se detectan objetos que superen el umbral configurado.
•	⚠️ Precaución (Cuchillo): Detección de arma blanca.
•	🚨 Alerta Crítica (Pistola/Arma Larga): Detección de arma de fuego con efecto visual de parpadeo.


Puede descargar el modelo .h5 de:

https://drive.google.com/file/d/12PtiCkNw5nY6QYZZ5OLNq2KUCocxPzcL/view?usp=sharing 

________________________________________
Desarrollado con fines de investigación y seguridad inteligente.
