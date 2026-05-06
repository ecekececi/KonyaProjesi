"""
Driver Guard AI — v2.0
======================
Yenilikler:
  • Telefon kullanım tespiti (YOLOv8n + MediaPipe Hands)
  • Bayılma tespiti (ani EAR düşüşü + boyun açısı)
  • Kademeli ses alarm sistemi (pygame mixer)
  • Merkez HTTP bildirim protokolü (JSON + ekran görüntüsü)
  • Hassaslaştırılmış alarm eşikleri

Kurulum:
  pip install opencv-python mediapipe tensorflow ultralytics pygame requests
  wget https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
import tensorflow as tf
from scipy.spatial.distance import euclidean
from collections import deque
from datetime import datetime
import threading
import base64
import json
import time
import requests
import pygame
from ultralytics import YOLO
from PIL import ImageFont, ImageDraw, Image # <--- BU SATIRI EKLEYİN


# ── AYARLAR ──────────────────────────────────────────────────────────
TFLITE_PATH          = 'driver_guard_final.tflite'
LANDMARKER_PATH      = 'face_landmarker.task'
HAND_LANDMARKER_PATH = 'hand_landmarker.task'
WEBCAM_ID            = 0
FPS                  = 20

# EAR / PERCLOS
EAR_THRESHOLD        = 0.25
GOZKIRPMA_ESIK       = 8
DIKKAT_ESIK          = 40
UYKU_ESIK            = 60
KRITIK_ESIK_GOP      = 100
BAYILMA_BOYUN_ESIK   = 38.0

# Risk skorları
RISK_NORMAL   = 30
RISK_DIKKAT   = 60
RISK_KRITIK   = 80

# Telefon tespiti
YOLO_CONF          = 0.55
TELEFON_DOGRULAMA  = 3
TELEFON_RISK       = 35
TELEFON_AKTIF_RISK = 55

# Kalibrasyon
KALIBRASYON_SURE = 30

# Merkez bildirim URL
MERKEZ_URL = "https://your-server.example.com/api/alert"

# ── YÜZ LANDMARKLARI ─────────────────────────────────────────────────
LEFT_EYE    = [362, 385, 387, 263, 373, 380]
RIGHT_EYE   = [33,  160, 158, 133, 153, 144]
NOSE_TIP    = 1
CHIN        = 152
LEFT_EYE_P  = 263
RIGHT_EYE_P = 33
LEFT_MOUTH  = 287
RIGHT_MOUTH = 57

CLASSES = ['ACİL', 'ERKEN_UYARI', 'NORMAL']
COLORS  = {
    'ACİL'       : (0, 0, 255),
    'ERKEN_UYARI': (0, 165, 255),
    'NORMAL'     : (0, 200, 0),
}

# ── MODEL YÜKLEME ────────────────────────────────────────────────────
interpreter = tf.lite.Interpreter(model_path=TFLITE_PATH)
interpreter.allocate_tensors()
input_details  = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# YOLOv8 — telefon tespiti
yolo_model = YOLO('yolov8n.pt')

# ── MEDİAPİPE YÜZ ────────────────────────────────────────────────────
BaseOptions           = mp_python.BaseOptions
FaceLandmarker        = mp_vision.FaceLandmarker
FaceLandmarkerOptions = mp_vision.FaceLandmarkerOptions
VisionRunningMode     = mp_vision.RunningMode

face_options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=LANDMARKER_PATH),
    running_mode=VisionRunningMode.IMAGE,
    num_faces=1,
)

# ── MEDİAPİPE EL (Tasks API — mediapipe 0.10+) ───────────────────────
HandLandmarker        = mp_vision.HandLandmarker
HandLandmarkerOptions = mp_vision.HandLandmarkerOptions

hand_options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=HAND_LANDMARKER_PATH),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.6,
)
hands_landmarker = HandLandmarker.create_from_options(hand_options)

# ── SES SİSTEMİ (pygame) ─────────────────────────────────────────────
pygame.mixer.init(frequency=44100, size=-16, channels=1, buffer=512)

def _tone(freq, dur_ms, vol=0.9):
    sr   = 44100
    t    = np.linspace(0, dur_ms / 1000, int(sr * dur_ms / 1000), False)
    wave = (vol * np.sin(2 * np.pi * freq * t) * 32767).astype(np.int16)
    snd  = pygame.sndarray.make_sound(wave)
    snd.play()
    pygame.time.delay(dur_ms + 10)

def ses_uyari():
    threading.Thread(target=lambda: _tone(600, 400), daemon=True).start()

def ses_dikkat():
    def _play():
        _tone(800, 250)
        _tone(1000, 250)
    threading.Thread(target=_play, daemon=True).start()

def ses_alarm():
    def _play():
        for f in [900, 1100, 1300, 1500]:
            _tone(f, 200)
    threading.Thread(target=_play, daemon=True).start()

def ses_siren(aktif_flag: list):
    def _play():
        while aktif_flag[0]:
            _tone(1000, 300)
            _tone(800,  300)
    threading.Thread(target=_play, daemon=True).start()

def ses_telefon():
    def _play():
        _tone(440, 150)
        _tone(880, 150)
        _tone(440, 150)
    threading.Thread(target=_play, daemon=True).start()

# ── DURUM DEĞİŞKENLERİ ───────────────────────────────────────────────
ear_history       = deque(maxlen=30)
risk_history      = deque(maxlen=FPS * 10)
log_kayitlari     = []

kapali_counter    = 0
alarm_aktif       = False
uyari_aktif       = False
uyku_alarm        = False
merkez_bildirildi = False
siren_aktif       = [False]

telefon_counter   = 0
telefon_aktif     = False
telefon_alarm_log = False

bayilma_suphesi   = False
bayilma_alarm     = False

# Kalibrasyon
kalibrasyon_tamam   = False
baseline_acil       = 0.0
baseline_erken      = 0.0
baseline_normal     = 0.0
acil_esik           = 0.0
erken_esik          = 0.0
kalibrasyon_veriler = []

# ── MERKEZ BİLDİRİM ──────────────────────────────────────────────────
def merkeze_bildir(olay_turu: str, risk_skoru: int, frame: np.ndarray, ek_bilgi: dict = None):
    zaman = datetime.now().isoformat()
    _, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
    img_b64 = base64.b64encode(buf).decode('utf-8')

    payload = {
        "timestamp"  : zaman,
        "event_type" : olay_turu,
        "risk_score" : risk_skoru,
        "image_b64"  : img_b64,
        "extra"      : ek_bilgi or {},
    }

    def _post():
        try:
            r = requests.post(MERKEZ_URL, json=payload, timeout=5)
            print(f"[MERKEZ] {olay_turu} gönderildi → HTTP {r.status_code}")
        except Exception as e:
            print(f"[MERKEZ] Bağlantı hatası ({e}). Log'a kaydedildi.")
            log_kayitlari.append(json.dumps({k: v for k, v in payload.items() if k != 'image_b64'}))

    threading.Thread(target=_post, daemon=True).start()

# ── TELEFON TESPİTİ ──────────────────────────────────────────────────
def telefon_tespit_et(frame: np.ndarray, el_landmarks_listesi):
    """
    el_landmarks_listesi: HandLandmarkerResult.hand_landmarks
    Her eleman, NormalizedLandmark listesidir.
    """
    results     = yolo_model(frame, classes=[67], conf=YOLO_CONF, verbose=False)
    telefon_bbox = None
    tespit_var   = False

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            telefon_bbox = (x1, y1, x2, y2)
            tespit_var   = True
            break

    if not tespit_var:
        return False, False, None

    aktif_kullanim = False
    if el_landmarks_listesi and telefon_bbox:
        tx1, ty1, tx2, ty2 = telefon_bbox
        t_cx = (tx1 + tx2) / 2
        t_cy = (ty1 + ty2) / 2
        h, w = frame.shape[:2]
        for el_lm in el_landmarks_listesi:
            for lm in el_lm:          # el_lm artık doğrudan NormalizedLandmark listesi
                ex = lm.x * w
                ey = lm.y * h
                mesafe = ((ex - t_cx)**2 + (ey - t_cy)**2) ** 0.5
                if mesafe < 100:
                    aktif_kullanim = True
                    break
            if aktif_kullanim:
                break

    return True, aktif_kullanim, telefon_bbox

# ── BAYILMA TESPİTİ ──────────────────────────────────────────────────
def bayilma_kontrol(ear: float, pitch: float, kapali_cnt: int) -> bool:
    return (ear < 0.10 and pitch > BAYILMA_BOYUN_ESIK and kapali_cnt >= FPS)

# ── YÜZ & GÖZ FONKSİYONLARI ─────────────────────────────────────────
def predict_emotion(face_img):
    img = cv2.resize(face_img, (48, 48))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = img.astype('float32') / 255.0
    img = img[np.newaxis, :, :, np.newaxis]
    interpreter.set_tensor(input_details[0]['index'], img)
    interpreter.invoke()
    probs = interpreter.get_tensor(output_details[0]['index'])[0]
    return CLASSES[np.argmax(probs)], probs

def calculate_ear(landmarks, eye_indices, w, h):
    pts = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in eye_indices]
    A = euclidean(pts[1], pts[5])
    B = euclidean(pts[2], pts[4])
    C = euclidean(pts[0], pts[3])
    return (A + B) / (2.0 * C)

def get_head_pose(landmarks, w, h):
    image_points = np.array([
        (landmarks[NOSE_TIP].x * w,    landmarks[NOSE_TIP].y * h),
        (landmarks[CHIN].x * w,        landmarks[CHIN].y * h),
        (landmarks[LEFT_EYE_P].x * w,  landmarks[LEFT_EYE_P].y * h),
        (landmarks[RIGHT_EYE_P].x * w, landmarks[RIGHT_EYE_P].y * h),
        (landmarks[LEFT_MOUTH].x * w,  landmarks[LEFT_MOUTH].y * h),
        (landmarks[RIGHT_MOUTH].x * w, landmarks[RIGHT_MOUTH].y * h),
    ], dtype="double")

    model_points = np.array([
        (0.0,    0.0,    0.0),
        (0.0,   -63.6, -12.5),
        (-43.3,  32.7, -26.0),
        (43.3,   32.7, -26.0),
        (-28.9, -28.9, -24.1),
        (28.9,  -28.9, -24.1),
    ])

    focal_length  = w
    camera_matrix = np.array([
        [focal_length, 0, w/2],
        [0, focal_length, h/2],
        [0, 0, 1]
    ], dtype="double")

    _, rotation_vec, _ = cv2.solvePnP(
        model_points, image_points, camera_matrix, np.zeros((4, 1))
    )
    rotation_mat, _ = cv2.Rodrigues(rotation_vec)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rotation_mat)
    return angles[0], angles[1]

# ── KALİBRASYON ──────────────────────────────────────────────────────
def kalibrasyon_hesapla():
    global baseline_acil, baseline_erken, baseline_normal
    global acil_esik, erken_esik, kalibrasyon_tamam

    n = len(kalibrasyon_veriler)
    baseline_acil   = kalibrasyon_veriler.count('ACİL')        / n
    baseline_erken  = kalibrasyon_veriler.count('ERKEN_UYARI') / n
    baseline_normal = kalibrasyon_veriler.count('NORMAL')       / n

    acil_esik  = min(baseline_acil  * 2.5 + 0.15, 0.60)
    erken_esik = min(baseline_erken * 2.5 + 0.20, 0.70)

    kalibrasyon_tamam = True
    print(f"\nKalibrasyon tamamlandı:")
    print(f"  Baseline ACİL        : %{baseline_acil*100:.1f}")
    print(f"  Baseline ERKEN_UYARI : %{baseline_erken*100:.1f}")
    print(f"  Baseline NORMAL      : %{baseline_normal*100:.1f}")
    print(f"  Acil alarm eşiği     : %{acil_esik*100:.1f}")
    print(f"  Erken uyarı eşiği    : %{erken_esik*100:.1f}\n")

def draw_kalibrasyon(frame, gecen_sure, toplam_sure, face_bulundu):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    if not face_bulundu:
        cv2.putText(frame, 'Yuz tespit edilemedi!', (w//2-180, h//2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        cv2.putText(frame, 'Lutfen kameraya bakin', (w//2-170, h//2+40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1)
        return frame

    ilerleme = min(gecen_sure / toplam_sure, 1.0)
    kalan    = max(0, toplam_sure - gecen_sure)

    cv2.putText(frame, 'KALİBRASYON', (w//2-130, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 200, 255), 3)
    cv2.putText(frame, 'Normal surat ifadenizle kameraya bakin',
                (w//2-270, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)

    bar_x1, bar_y1 = 80, h//2 - 20
    bar_x2, bar_y2 = w-80, h//2 + 20
    cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), (80, 80, 80), -1)
    cv2.rectangle(frame, (bar_x1, bar_y1),
                  (bar_x1 + int((bar_x2-bar_x1)*ilerleme), bar_y2),
                  (0, 200, 255), -1)
    cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), (200, 200, 200), 2)

    cv2.putText(frame, f'%{ilerleme*100:.0f}', (w//2-25, h//2+55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, f'{kalan:.0f} saniye kaldi', (w//2-100, h//2+90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
    return frame

# ── RİSK HESAPLAMA ───────────────────────────────────────────────────
def calculate_risk(emotion, probs, ear, pitch, yaw,
                   telefon_var=False, telefon_aktif_kul=False):
    global kapali_counter, uyku_alarm, merkez_bildirildi, bayilma_suphesi

    score = 0

    acil_p  = float(probs[0])
    erken_p = float(probs[1])
    if acil_p > acil_esik:
        sapma  = (acil_p - baseline_acil) / max(1 - baseline_acil, 0.01)
        score += int(sapma * 30)
    if erken_p > erken_esik:
        sapma  = (erken_p - baseline_erken) / max(1 - baseline_erken, 0.01)
        score += int(sapma * 15)

    if ear < EAR_THRESHOLD:
        kapali_counter += 1
    else:
        kapali_counter    = 0
        uyku_alarm        = False
        merkez_bildirildi = False
        bayilma_suphesi   = False

    if kapali_counter >= KRITIK_ESIK_GOP:
        score += 70
        uyku_alarm = True
    elif kapali_counter >= UYKU_ESIK:
        score += 55
        uyku_alarm = True
    elif kapali_counter >= DIKKAT_ESIK:
        score += 30
    elif kapali_counter >= GOZKIRPMA_ESIK:
        score += 10

    ear_history.append(1 if ear < EAR_THRESHOLD else 0)
    perclos = sum(ear_history) / len(ear_history)
    score  += int(perclos * 15)

    if pitch > 15:
        score += 20
    elif abs(yaw) > 25:
        score += 15

    if bayilma_kontrol(ear, pitch, kapali_counter):
        bayilma_suphesi = True
        score = 100

    if telefon_aktif_kul:
        score += TELEFON_AKTIF_RISK
    elif telefon_var:
        score += TELEFON_RISK

    return min(score, 100)

def get_status(score):
    if score <= RISK_NORMAL:
        return 'NORMAL',  (0, 200, 0)
    elif score <= RISK_DIKKAT:
        return 'DİKKAT',  (0, 165, 255)
    elif score <= RISK_KRITIK:
        return 'ALARM!',  (0, 100, 255)
    else:
        return 'KRİTİK!', (0, 0, 255)

# ── ALARM KONTROL ─────────────────────────────────────────────────────
_son_uyari_zamani = 0.0
_son_alarm_zamani = 0.0

def kontrol_alarm(score: int, frame: np.ndarray):
    global alarm_aktif, uyari_aktif, merkez_bildirildi
    global siren_aktif, _son_uyari_zamani, _son_alarm_zamani
    global telefon_alarm_log, bayilma_alarm

    risk_history.append(score)
    ort   = sum(risk_history) / len(risk_history)
    now   = time.time()
    zaman = datetime.now().strftime('%H:%M:%S')

    if bayilma_suphesi and not bayilma_alarm:
        bayilma_alarm = True
        mesaj = f"[{zaman}] BAYILMA TESPİTİ — ACİL MERKEZ BİLDİRİMİ"
        log_kayitlari.append(mesaj)
        print(f"\n{'!'*60}\n{mesaj}\n{'!'*60}")
        merkeze_bildir("BAYILMA", 100, frame, {"kapali_cnt": kapali_counter})
        if not siren_aktif[0]:
            siren_aktif[0] = True
            ses_siren(siren_aktif)
        return ort

    if kapali_counter >= KRITIK_ESIK_GOP and not merkez_bildirildi:
        merkez_bildirildi = True
        mesaj = f"[{zaman}] UYKU ALARMI — {kapali_counter/FPS:.1f}sn — MERKEZE BİLDİRİLDİ"
        log_kayitlari.append(mesaj)
        print(f"\n{'!'*60}\n{mesaj}\n{'!'*60}")
        merkeze_bildir("UZUN_UYKU", score, frame, {"sure_sn": kapali_counter/FPS})
        if not siren_aktif[0]:
            siren_aktif[0] = True
            ses_siren(siren_aktif)
    elif kapali_counter == UYKU_ESIK:
        mesaj = f"[{zaman}] UYKU ALARMI — {kapali_counter/FPS:.1f}sn"
        log_kayitlari.append(mesaj)
        print(mesaj)
        ses_alarm()

    if ort > RISK_KRITIK:
        if not alarm_aktif:
            alarm_aktif = True
            mesaj = f"[{zaman}] KRİTİK RİSK — Ort: {ort:.0f}"
            log_kayitlari.append(mesaj)
            print(mesaj)
            merkeze_bildir("KRITIK_RISK", int(ort), frame)
        if now - _son_alarm_zamani > 8 and not siren_aktif[0]:
            _son_alarm_zamani = now
            ses_alarm()
    else:
        if alarm_aktif:
            siren_aktif[0] = False
        alarm_aktif = False

    if ort > RISK_DIKKAT:
        if not uyari_aktif:
            uyari_aktif = True
            mesaj = f"[{zaman}] UYARI — Ort: {ort:.0f}"
            log_kayitlari.append(mesaj)
            print(mesaj)
        if now - _son_uyari_zamani > 5:
            _son_uyari_zamani = now
            ses_dikkat()
    elif ort > RISK_NORMAL:
        if now - _son_uyari_zamani > 10:
            _son_uyari_zamani = now
            ses_uyari()
        uyari_aktif = False
    else:
        uyari_aktif = False

    return ort

# ── UI ────────────────────────────────────────────────────────────────
def draw_ui(frame, emotion, probs, ear, pitch, yaw,
            score, ort_risk, status, color,
            telefon_var=False, telefon_aktif_kul=False):
    h, w = frame.shape[:2]

    for i, (cls, p) in enumerate(zip(CLASSES, probs)):
        bar_w = int(p * 150)
        cv2.rectangle(frame, (10, 20+i*28), (10+bar_w, 38+i*28), COLORS[cls], -1)
        cv2.rectangle(frame, (10, 20+i*28), (160, 38+i*28), (180, 180, 180), 1)
        cv2.putText(frame, f'{cls}: %{p*100:.0f}', (165, 36+i*28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)

    cv2.putText(frame,
                f'Baseline A:%{baseline_acil*100:.0f} E:%{baseline_erken*100:.0f}',
                (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 150, 150), 1)

    ear_color = (0, 0, 255) if ear < EAR_THRESHOLD else (255, 255, 255)
    cv2.putText(frame, f'EAR: {ear:.3f}',     (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.55, ear_color, 1)
    cv2.putText(frame, f'Pitch: {pitch:.1f}', (10, 143), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.putText(frame, f'Yaw:   {yaw:.1f}',   (10, 166), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    if kapali_counter >= GOZKIRPMA_ESIK:
        sure_sn = kapali_counter / FPS
        if bayilma_suphesi:
            goz_color = (0, 0, 255)
            goz_msg   = 'BAYILMA TESPİTİ! ACİL!'
        elif kapali_counter >= KRITIK_ESIK_GOP:
            goz_color = (0, 0, 255)
            goz_msg   = f'UYKU! {sure_sn:.1f}sn -> MERKEZE BİLDİRİLDİ'
        elif kapali_counter >= UYKU_ESIK:
            goz_color = (0, 0, 255)
            goz_msg   = f'UYKU ALARMI! {sure_sn:.1f}sn'
        elif kapali_counter >= DIKKAT_ESIK:
            goz_color = (0, 165, 255)
            goz_msg   = f'Goz kapali: {sure_sn:.1f}sn - DİKKAT'
        else:
            goz_color = (0, 200, 255)
            goz_msg   = f'Goz kapali: {sure_sn:.1f}sn'
        cv2.putText(frame, goz_msg, (10, 189),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, goz_color, 2)

    if telefon_aktif_kul:
        cv2.putText(frame, 'TELEFON KULLANIMI TESPİT EDİLDİ!', (10, 212),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 100, 255), 2)
    elif telefon_var:
        cv2.putText(frame, 'Telefon goruntude var', (10, 212),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 165, 255), 1)

    bar_w = int((score / 100) * (w - 40))
    cv2.rectangle(frame, (20, h-100), (w-20, h-75), (50, 50, 50), -1)
    cv2.rectangle(frame, (20, h-100), (20+bar_w, h-75), color, -1)
    cv2.putText(frame, f'Risk: {score}/100  Ort: {ort_risk:.0f}',
                (20, h-108), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    cv2.putText(frame, status, (20, h-45),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

    if bayilma_alarm:
        cv2.rectangle(frame, (0, h-30), (w, h), (0, 0, 180), -1)
        cv2.putText(frame, '!! BAYILMA TESPİTİ - ACİL DURUM !!',
                    (w//2-220, h-8), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    elif merkez_bildirildi:
        cv2.rectangle(frame, (0, h-30), (w, h), (0, 0, 150), -1)
        cv2.putText(frame, '!! MERKEZE BİLDİRİLDİ - UYKU TESPİT EDİLDİ !!',
                    (10, h-8), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    elif alarm_aktif:
        cv2.rectangle(frame, (0, h-30), (w, h), (0, 0, 180), -1)
        cv2.putText(frame, '!! KRİTİK RİSK !!',
                    (w//2-120, h-8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    elif telefon_aktif_kul:
        cv2.rectangle(frame, (0, h-30), (w, h), (0, 80, 200), -1)
        cv2.putText(frame, 'TELEFON KULLANIMI - YAVAŞLAYIN',
                    (w//2-200, h-8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    elif uyari_aktif:
        cv2.rectangle(frame, (0, h-30), (w, h), (0, 100, 200), -1)
        cv2.putText(frame, 'MOLA ÖNERİLİR',
                    (w//2-120, h-8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    return frame

# ── ANA DÖNGÜ ─────────────────────────────────────────────────────────
cap = cv2.VideoCapture(WEBCAM_ID)

with FaceLandmarker.create_from_options(face_options) as landmarker:
    print("Driver Guard AI v2.0 basladi.")
    print(f"Kalibrasyon suresi: {KALIBRASYON_SURE} saniye")
    print("Q ile kapat.\n")

    kalibrasyon_baslangic = None

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        h, w   = frame.shape[:2]
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        face_result  = landmarker.detect(mp_img)
        face_bulundu = bool(face_result.face_landmarks)

        # ── El tespiti (Tasks API) ──────────────────────────────────
        el_result     = hands_landmarker.detect(mp_img)
        el_lm_listesi = el_result.hand_landmarks or []   # List[List[NormalizedLandmark]]

        if not kalibrasyon_tamam:
            if face_bulundu:
                if kalibrasyon_baslangic is None:
                    kalibrasyon_baslangic = cv2.getTickCount()

                gecen = (cv2.getTickCount() - kalibrasyon_baslangic) / cv2.getTickFrequency()
                lm    = face_result.face_landmarks[0]
                xs    = [int(l.x * w) for l in lm]
                ys    = [int(l.y * h) for l in lm]
                x1    = max(0, min(xs)-20)
                x2    = min(w, max(xs)+20)
                y1    = max(0, min(ys)-20)
                y2    = min(h, max(ys)+20)
                face_img = frame[y1:y2, x1:x2]

                if face_img.size > 0:
                    emotion, _ = predict_emotion(face_img)
                    kalibrasyon_veriler.append(emotion)

                frame = draw_kalibrasyon(frame, gecen, KALIBRASYON_SURE, True)

                if gecen >= KALIBRASYON_SURE:
                    kalibrasyon_hesapla()
            else:
                kalibrasyon_baslangic = None
                frame = draw_kalibrasyon(frame, 0, KALIBRASYON_SURE, False)

        else:
            tel_var, tel_aktif, tel_bbox = telefon_tespit_et(frame, el_lm_listesi)

            if tel_var:
                telefon_counter = min(telefon_counter + 1, TELEFON_DOGRULAMA * 2)
            else:
                telefon_counter = max(telefon_counter - 1, 0)

            onaylandi      = telefon_counter >= TELEFON_DOGRULAMA
            tel_aktif_onay = onaylandi and tel_aktif

            if tel_aktif_onay and not telefon_alarm_log:
                telefon_alarm_log = True
                zaman = datetime.now().strftime('%H:%M:%S')
                mesaj = f"[{zaman}] TELEFON KULLANIYOR"
                log_kayitlari.append(mesaj)
                print(mesaj)
                ses_telefon()
                merkeze_bildir("TELEFON_KULLANIMI", TELEFON_AKTIF_RISK, frame)
            elif not tel_aktif_onay:
                telefon_alarm_log = False

            if onaylandi and tel_bbox:
                tx1, ty1, tx2, ty2 = tel_bbox
                renk   = (0, 100, 255) if tel_aktif_onay else (0, 165, 255)
                cv2.rectangle(frame, (tx1, ty1), (tx2, ty2), renk, 2)
                etiket = "TEL: KULLANIYOR" if tel_aktif_onay else "TEL: GORUNTUDE"
                cv2.putText(frame, etiket, (tx1, ty1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, renk, 2)

            if face_bulundu:
                lm = face_result.face_landmarks[0]

                left_ear   = calculate_ear(lm, LEFT_EYE,  w, h)
                right_ear  = calculate_ear(lm, RIGHT_EYE, w, h)
                ear        = (left_ear + right_ear) / 2.0
                pitch, yaw = get_head_pose(lm, w, h)

                xs = [int(l.x * w) for l in lm]
                ys = [int(l.y * h) for l in lm]
                x1 = max(0, min(xs)-20)
                x2 = min(w, max(xs)+20)
                y1 = max(0, min(ys)-20)
                y2 = min(h, max(ys)+20)
                face_img = frame[y1:y2, x1:x2]

                if face_img.size > 0:
                    emotion, probs = predict_emotion(face_img)
                else:
                    emotion, probs = 'NORMAL', np.array([0, 0, 1])

                score    = calculate_risk(emotion, probs, ear, pitch, yaw,
                                          telefon_var=onaylandi,
                                          telefon_aktif_kul=tel_aktif_onay)
                ort_risk = kontrol_alarm(score, frame)
                status, color = get_status(score)

                cv2.rectangle(frame, (x1, y1), (x2, y2), COLORS[emotion], 2)
                cv2.putText(frame, emotion, (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLORS[emotion], 2)

                frame = draw_ui(frame, emotion, probs, ear, pitch, yaw,
                                score, ort_risk, status, color,
                                telefon_var=onaylandi,
                                telefon_aktif_kul=tel_aktif_onay)
            else:
                cv2.putText(frame, 'Yuz tespit edilemedi', (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (150, 150, 150), 2)
                if onaylandi:
                    frame = draw_ui(frame, 'NORMAL', np.array([0, 0, 1]),
                                    0.3, 0, 0, TELEFON_RISK if onaylandi else 0,
                                    0, 'UYARI', (0, 165, 255),
                                    telefon_var=onaylandi,
                                    telefon_aktif_kul=tel_aktif_onay)

        cv2.imshow('Driver Guard AI v2', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# ── KAPATMA ──────────────────────────────────────────────────────────
siren_aktif[0] = False
cap.release()
cv2.destroyAllWindows()
hands_landmarker.close()   # Eski: hands_model.close()
pygame.mixer.quit()

if log_kayitlari:
    print("\n── Oturum Loglari ──")
    for log in log_kayitlari:
        print(log)
else:
    print("\nOturumda alarm olusмади.")
