import os
import cv2
import numpy as np
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
from ultralytics import YOLO
from ensemble_boxes import weighted_boxes_fusion

app = Flask(__name__)
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Загружаем двух помощников
print("Загрузка помощников...")
model1 = YOLO('best_model.pt')   # первый помощник (5 классов)
model2 = YOLO('yolo11n.pt')      # второй помощник (морской мусор)
print("Оба помощника загружены!")

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def calculate_tickets(detections):
    tickets = 0
    rewards = {
        'plastic': 1, 'bottle': 1, 'Plastic Bottle': 1,
        'glass': 2, 'Glass Bottle': 2,
        'metal': 3, 'can': 3, 'Metal Can': 3,
        'paper': 1,
    }
    for d in detections:
        name = d['name'].lower()
        for key, value in rewards.items():
            if key in name:
                tickets += value
                break
    return tickets

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/detect', methods=['POST'])
def detect_objects():
    if 'file' not in request.files:
        return jsonify({"error": "Нет файла"}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "Файл не выбран"}), 400
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)
        try:
            img = cv2.imread(filepath)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w = img.shape[:2]

            boxes_list = []
            scores_list = []
            labels_list = []

            # Первый помощник
            r1 = model1(img_rgb)
            if r1[0].boxes:
                boxes_list.append(r1[0].boxes.xyxy.cpu().numpy())
                scores_list.append(r1[0].boxes.conf.cpu().numpy())
                labels_list.append(r1[0].boxes.cls.cpu().numpy().astype(int))

            # Второй помощник
            r2 = model2(img_rgb)
            if r2[0].boxes:
                boxes_list.append(r2[0].boxes.xyxy.cpu().numpy())
                scores_list.append(r2[0].boxes.conf.cpu().numpy())
                labels_list.append(r2[0].boxes.cls.cpu().numpy().astype(int))

            final_detections = []
            if boxes_list:
                # Нормализуем
                norm_boxes = []
                for boxes in boxes_list:
                    if len(boxes) == 0:
                        norm_boxes.append(np.empty((0,4)))
                        continue
                    b = boxes.copy()
                    b[:, [0,2]] /= w
                    b[:, [1,3]] /= h
                    norm_boxes.append(b)
                # Объединяем
                fused_boxes, fused_scores, fused_labels = weighted_boxes_fusion(
                    norm_boxes, scores_list, labels_list,
                    weights=[1,1], iou_thr=0.5, skip_box_thr=0.0001
                )
                if len(fused_boxes) > 0:
                    fused_boxes[:, [0,2]] *= w
                    fused_boxes[:, [1,3]] *= h
                    for box, score, label in zip(fused_boxes, fused_scores, fused_labels):
                        name = model2.names.get(int(label), 'unknown')
                        final_detections.append({'name': name, 'confidence': float(score)})

            tickets = calculate_tickets(final_detections)
            return jsonify({"detections": final_detections, "total_tickets": tickets})
        except Exception as e:
            return jsonify({"error": str(e)}), 500
        finally:
            if os.path.exists(filepath):
                os.remove(filepath)
    return jsonify({"error": "Неподдерживаемый тип"}), 400

if __name__ == '__main__':
    app.run(debug=True)