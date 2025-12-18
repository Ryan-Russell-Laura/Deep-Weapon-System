import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import time
from datetime import datetime

# ================================
# CONFIGURACIÓN
# ================================
classes = ["cuchillo", "pistola", "arma_larga"]
model = load_model("modelo_armas_mobilenet.h5")

img_size = (224, 224)

# Umbral de confianza para detecciones válidas
CONFIDENCE_THRESHOLD = 0.90  # 90% de confianza mínima
LOW_CONFIDENCE_THRESHOLD = 0.50  # Para mostrar advertencias de baja confianza

# Colores profesionales (BGR format)
COLORS = {
    'primary': (42, 42, 42),        # Gris oscuro
    'secondary': (70, 70, 70),      # Gris medio
    'accent': (0, 165, 255),        # Naranja profesional
    'success': (0, 200, 0),         # Verde
    'warning': (0, 255, 255),       # Amarillo
    'danger': (0, 0, 255),          # Rojo
    'white': (255, 255, 255),
    'black': (0, 0, 0),
    'text_light': (220, 220, 220),
    'panel_bg': (30, 30, 30),
    'status_safe': (100, 255, 100),
    'status_alert': (0, 100, 255)
}

# Estados de alerta
ALERT_LEVELS = {
    'cuchillo': {'color': COLORS['warning'], 'level': 'PRECAUCION', 'icon': '⚠️'},
    'pistola': {'color': COLORS['danger'], 'level': 'ALERTA ALTA', 'icon': '🚨'},
    'arma_larga': {'color': COLORS['danger'], 'level': 'ALERTA CRITICA', 'icon': '🚨'}
}

# Variables globales para efectos
last_prediction_time = 0
confidence_history = []
fps_counter = 0
fps_start_time = time.time()
current_fps = 0

# ================================
# FUNCIONES DE APOYO
# ================================
def preprocess_frame(frame):
    resized = cv2.resize(frame, img_size)
    normalized = tf.keras.applications.mobilenet.preprocess_input(resized)
    return np.expand_dims(normalized, axis=0)

def draw_rounded_rectangle(img, pt1, pt2, color, thickness=-1, radius=10):
    """Dibuja un rectangulo con esquinas redondeadas"""
    x1, y1 = pt1
    x2, y2 = pt2
    
    # Rectángulo principal
    cv2.rectangle(img, (x1 + radius, y1), (x2 - radius, y2), color, thickness)
    cv2.rectangle(img, (x1, y1 + radius), (x2, y2 - radius), color, thickness)
    
    # Esquinas redondeadas
    cv2.circle(img, (x1 + radius, y1 + radius), radius, color, thickness)
    cv2.circle(img, (x2 - radius, y1 + radius), radius, color, thickness)
    cv2.circle(img, (x1 + radius, y2 - radius), radius, color, thickness)
    cv2.circle(img, (x2 - radius, y2 - radius), radius, color, thickness)

def draw_progress_bar(img, x, y, width, height, progress, color, bg_color):
    """Dibuja una barra de progreso moderna"""
    # Fondo de la barra
    draw_rounded_rectangle(img, (x, y), (x + width, y + height), bg_color, -1, 3)
    
    # Progreso
    if progress > 0:
        progress_width = int(width * progress)
        draw_rounded_rectangle(img, (x, y), (x + progress_width, y + height), color, -1, 3)

def get_confidence_color(confidence):
    """Retorna el color basado en el nivel de confianza"""
    if confidence >= 0.8:
        return COLORS['success']
    elif confidence >= 0.6:
        return COLORS['warning']
    else:
        return COLORS['danger']

def draw_status_indicator(img, x, y, status, is_threat=False):
    """Dibuja un indicador de estado circular"""
    color = COLORS['status_alert'] if is_threat else COLORS['status_safe']
    cv2.circle(img, (x, y), 8, color, -1)
    cv2.circle(img, (x, y), 10, COLORS['white'], 2)

def draw_interface(frame, prediction_text, confidence, max_confidence, is_valid_detection):
    global current_fps
    
    height, width, _ = frame.shape
    
    # ================================
    # PANEL SUPERIOR PRINCIPAL
    # ================================
    panel_height = 120
    overlay = frame.copy()
    
    # Fondo del panel con gradiente simulado
    cv2.rectangle(overlay, (0, 0), (width, panel_height), COLORS['panel_bg'], -1)
    
    # Línea de acento - cambia color según estado de detección
    accent_color = COLORS['accent'] if is_valid_detection else COLORS['success']
    cv2.rectangle(overlay, (0, 0), (width, 4), accent_color, -1)
    
    alpha = 0.92
    frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
    
    # ================================
    # TÍTULO Y INFORMACIÓN PRINCIPAL
    # ================================
    # Título principal
    title = "DEEPWEAPON"
    subtitle = "Sistema de Deteccion Inteligente de Armas"
    
    font = cv2.FONT_HERSHEY_DUPLEX
    title_scale = 1.2
    subtitle_scale = 0.6
    
    # Título
    title_size = cv2.getTextSize(title, font, title_scale, 2)[0]
    title_x = (width - title_size[0]) // 2
    cv2.putText(frame, title, (title_x, 35), font, title_scale, accent_color, 2, cv2.LINE_AA)
    
    # Subtítulo
    subtitle_size = cv2.getTextSize(subtitle, font, subtitle_scale, 1)[0]
    subtitle_x = (width - subtitle_size[0]) // 2
    cv2.putText(frame, subtitle, (subtitle_x, 58), font, subtitle_scale, COLORS['text_light'], 1, cv2.LINE_AA)
    
    # ================================
    # INFORMACIÓN DE ESTADO
    # ================================
    # Timestamp
    timestamp = datetime.now().strftime("%H:%M:%S")
    cv2.putText(frame, f"Tiempo: {timestamp}", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS['text_light'], 1)
    
    # FPS
    cv2.putText(frame, f"FPS: {current_fps:.1f}", (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS['text_light'], 1)
    
    # Estado del sistema
    system_status = "Amenaza Detectada" if is_valid_detection else "Area Segura"
    status_color = COLORS['danger'] if is_valid_detection else COLORS['success']
    draw_status_indicator(frame, width - 30, 90, system_status, is_valid_detection)
    cv2.putText(frame, system_status, (width - 150, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.4, status_color, 1)
    
    # ================================
    # PANEL DE PREDICCIÓN
    # ================================
    pred_panel_y = panel_height + 20
    pred_panel_height = 160
    
    # Fondo del panel de predicción
    overlay2 = frame.copy()
    
    # Color del panel según el estado
    panel_color = COLORS['secondary'] if not is_valid_detection else COLORS['primary']
    draw_rounded_rectangle(overlay2, (20, pred_panel_y), (width - 20, pred_panel_y + pred_panel_height), panel_color, -1, 15)
    frame = cv2.addWeighted(overlay2, 0.9, frame, 0.1, 0)
    
    if is_valid_detection:
        # DETECCIÓN VÁLIDA
        alert_info = ALERT_LEVELS[prediction_text]
        threat_color = alert_info['color']
        alert_level = alert_info['level']
        icon = alert_info['icon']
        
        # Efecto de parpadeo para amenazas críticas
        if prediction_text in ['pistola', 'arma_larga'] and int(time.time() * 2) % 2:
            cv2.rectangle(frame, (20, pred_panel_y), (width - 20, pred_panel_y + pred_panel_height), threat_color, 3)
        
        # Título de detección
        detection_title = f"🚨 DETECCION: {alert_level}"
        cv2.putText(frame, detection_title, (40, pred_panel_y + 30), cv2.FONT_HERSHEY_DUPLEX, 0.8, threat_color, 2)
        
        # Objeto detectado
        object_text = f"Arma detectada: {prediction_text.upper()}"
        cv2.putText(frame, object_text, (40, pred_panel_y + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLORS['white'], 2)
        
        # Confianza con barra de progreso
        conf_text = f"Confianza: {confidence:.1%}"
        cv2.putText(frame, conf_text, (40, pred_panel_y + 85), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS['text_light'], 1)
        
        # Barra de progreso de confianza
        bar_x = 40
        bar_y = pred_panel_y + 95
        bar_width = 200
        bar_height = 12
        
        conf_color = get_confidence_color(confidence)
        draw_progress_bar(frame, bar_x, bar_y, bar_width, bar_height, confidence, conf_color, COLORS['primary'])
        
        # Porcentaje en la barra
        cv2.putText(frame, f"{confidence:.1%}", (bar_x + bar_width + 10, bar_y + 9), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLORS['white'], 1)
        
        # Tiempo de detección
        cv2.putText(frame, f"Detectado a las: {timestamp}", (40, pred_panel_y + 120), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS['text_light'], 1)
        
    else:
        # ÁREA SEGURA
        # Título de estado seguro
        safe_title = "✅ ESTADO: AREA SEGURA"
        cv2.putText(frame, safe_title, (40, pred_panel_y + 30), cv2.FONT_HERSHEY_DUPLEX, 0.8, COLORS['success'], 2)
        
        # Mensaje de seguridad
        safe_message = "No se detectan amenazas en el area monitoreada"
        cv2.putText(frame, safe_message, (40, pred_panel_y + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS['text_light'], 1)
        
        # Información de la predicción actual (pero no como amenaza)
        if confidence > LOW_CONFIDENCE_THRESHOLD:
            low_conf_text = f"Objeto detectado: {prediction_text} (Confianza: {confidence:.1%})"
            cv2.putText(frame, low_conf_text, (40, pred_panel_y + 85), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS['warning'], 1)
            cv2.putText(frame, "⚠️ Confianza insuficiente para alerta", (40, pred_panel_y + 105), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS['warning'], 1)
        else:
            cv2.putText(frame, "Sistema monitoreando continuamente...", (40, pred_panel_y + 85), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS['text_light'], 1)
        
        # Umbral de confianza
        threshold_text = f"Umbral de deteccion: {CONFIDENCE_THRESHOLD:.0%}"
        cv2.putText(frame, threshold_text, (40, pred_panel_y + 125), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS['text_light'], 1)
    
    # Confianza máxima
    max_conf_text = f"Confianza maxima registrada: {max_confidence:.1%}"
    cv2.putText(frame, max_conf_text, (40, pred_panel_y + 145), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS['text_light'], 1)
    
    # ================================
    # PANEL DE ESTADÍSTICAS
    # ================================
    stats_panel_y = pred_panel_y + pred_panel_height + 20
    
    # Historial de confianza (mini gráfico)
    if len(confidence_history) > 1:
        cv2.putText(frame, "Historial de Confianza:", (40, stats_panel_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS['text_light'], 1)
        
        # Dibujar mini gráfico
        graph_x = 40
        graph_y = stats_panel_y + 20
        graph_width = 300
        graph_height = 50
        
        # Fondo del gráfico
        cv2.rectangle(frame, (graph_x, graph_y), (graph_x + graph_width, graph_y + graph_height), COLORS['primary'], -1)
        
        # Línea del umbral
        threshold_y = graph_y + graph_height - int(CONFIDENCE_THRESHOLD * graph_height)
        cv2.line(frame, (graph_x, threshold_y), (graph_x + graph_width, threshold_y), COLORS['danger'], 1)
        cv2.putText(frame, f"Umbral {CONFIDENCE_THRESHOLD:.0%}", (graph_x + graph_width + 5, threshold_y + 5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, COLORS['danger'], 1)
        
        # Líneas del gráfico
        if len(confidence_history) > 1:
            points = []
            for i, conf in enumerate(confidence_history[-50:]):  # Últimos 50 valores
                x = graph_x + int((i / len(confidence_history[-50:])) * graph_width)
                y = graph_y + graph_height - int(conf * graph_height)
                points.append((x, y))
            
            for i in range(len(points) - 1):
                line_color = COLORS['danger'] if confidence_history[-50:][i] >= CONFIDENCE_THRESHOLD else COLORS['accent']
                cv2.line(frame, points[i], points[i + 1], line_color, 2)
    
    # ================================
    # INSTRUCCIONES
    # ================================
    instructions_y = height - 80
    cv2.putText(frame, "Controles: 'q'=Salir | 'r'=Reiniciar | '1-4'=Umbral | '+/-'=Ajustar", 
                (20, instructions_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS['text_light'], 1)
    
    # Mostrar umbral actual
    threshold_text = f"Umbral actual: {CONFIDENCE_THRESHOLD:.0%}"
    cv2.putText(frame, threshold_text, (20, instructions_y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS['accent'], 1)
    
    # Indicador de grabación (opcional)
    rec_color = COLORS['danger'] if is_valid_detection else COLORS['success']
    cv2.circle(frame, (width - 30, instructions_y - 5), 5, rec_color, -1)
    status_text = "ALERT" if is_valid_detection else "SAFE"
    cv2.putText(frame, status_text, (width - 70, instructions_y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, rec_color, 1)
    
    return frame

# ================================
# INICIO DE CÁMARA
# ================================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ No se pudo acceder a la camara.")
    exit()

# Configurar resolución de cámara
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)

print("🎥 Cámara iniciada. Controles disponibles:")
print("   'q' - Salir del sistema")
print("   'r' - Reiniciar estadisticas")
print("   '1' - Umbral 50% (Bajo)")
print("   '2' - Umbral 70% (Medio)")
print("   '3' - Umbral 90% (Alto - Recomendado)")
print("   '4' - Umbral 95% (Muy Alto)")
print("   '+' - Aumentar umbral en 5%")
print("   '-' - Disminuir umbral en 5%")
print(f"🎯 Umbral actual de deteccion: {CONFIDENCE_THRESHOLD:.0%}")

# Variables para estadísticas
max_confidence = 0
frame_count = 0
valid_detections = 0
total_detections = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Error al capturar imagen.")
        break
    
    frame_count += 1
    total_detections += 1
    
    # Calcular FPS
    if frame_count % 10 == 0:
        current_time = time.time()
        if current_time - fps_start_time > 0:
            current_fps = 10 / (current_time - fps_start_time)
            fps_start_time = current_time
    
    # Procesar y predecir
    input_data = preprocess_frame(frame)
    predictions = model.predict(input_data, verbose=0)
    
    # Obtener clase y confianza
    pred_index = np.argmax(predictions)
    pred_class = classes[pred_index]
    confidence = predictions[0][pred_index]
    
    # Determinar si es una detección válida
    is_valid_detection = confidence >= CONFIDENCE_THRESHOLD
    
    if is_valid_detection:
        valid_detections += 1
        print(f"🚨 ALERTA: {pred_class.upper()} detectado con {confidence:.1%} de confianza")
    
    # Actualizar estadísticas
    confidence_history.append(confidence)
    if len(confidence_history) > 100:  # Mantener solo los últimos 100
        confidence_history.pop(0)
    
    if confidence > max_confidence:
        max_confidence = confidence
    
    # Dibujar interfaz mejorada
    frame = draw_interface(frame, pred_class, confidence, max_confidence, is_valid_detection)
    
    # Mostrar ventana
    cv2.imshow("DeepWeapon - Sistema de Deteccion Profesional", frame)
    
    # Controles de teclado
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('r'):
        # Reiniciar estadísticas
        confidence_history.clear()
        max_confidence = 0
        valid_detections = 0
        total_detections = 0
        print("📊 Estadisticas reiniciadas")
    elif key == ord('1'):
        # Umbral 50% - Bajo
        CONFIDENCE_THRESHOLD = 0.50
        print(f"🎯 Umbral cambiado a: {CONFIDENCE_THRESHOLD:.0%} (BAJO - Mas detecciones, menos precision)")
    elif key == ord('2'):
        # Umbral 70% - Medio
        CONFIDENCE_THRESHOLD = 0.70
        print(f"🎯 Umbral cambiado a: {CONFIDENCE_THRESHOLD:.0%} (MEDIO - Balance entre deteccion y precision)")
    elif key == ord('3'):
        # Umbral 90% - Alto (Recomendado)
        CONFIDENCE_THRESHOLD = 0.90
        print(f"🎯 Umbral cambiado a: {CONFIDENCE_THRESHOLD:.0%} (ALTO - Recomendado para produccion)")
    elif key == ord('4'):
        # Umbral 95% - Muy Alto
        CONFIDENCE_THRESHOLD = 0.95
        print(f"🎯 Umbral cambiado a: {CONFIDENCE_THRESHOLD:.0%} (MUY ALTO - Solo detecciones extremadamente confiables)")
    elif key == ord('+') or key == ord('='):
        # Aumentar umbral
        if CONFIDENCE_THRESHOLD < 0.95:
            CONFIDENCE_THRESHOLD = min(0.95, CONFIDENCE_THRESHOLD + 0.05)
            print(f"🎯 Umbral aumentado a: {CONFIDENCE_THRESHOLD:.0%}")
        else:
            print("⚠️ Umbral ya esta en el maximo (95%)")
    elif key == ord('-'):
        # Disminuir umbral
        if CONFIDENCE_THRESHOLD > 0.30:
            CONFIDENCE_THRESHOLD = max(0.30, CONFIDENCE_THRESHOLD - 0.05)
            print(f"🎯 Umbral disminuido a: {CONFIDENCE_THRESHOLD:.0%}")
        else:
            print("⚠️ Umbral ya esta en el minimo (30%)")

# ================================
# LIBERAR RECURSOS
# ================================
cap.release()
cv2.destroyAllWindows()

# Mostrar estadísticas finales
print("\n" + "="*50)
print("📊 ESTADISTICAS FINALES DEL SISTEMA")
print("="*50)
print(f"🎯 Detecciones validas: {valid_detections}")
print(f"📈 Total de frames procesados: {total_detections}")
print(f"🎪 Precision del sistema: {(valid_detections/total_detections)*100:.1f}%")
print(f"📊 Confianza maxima alcanzada: {max_confidence:.1%}")
print(f"🎯 Umbral de confianza usado: {CONFIDENCE_THRESHOLD:.0%}")
print("🔒 Sistema cerrado correctamente.")
