import os
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

# ==========================================
# 1. KONFIGURASI & CEK GPU
# ==========================================
print("=== SISTEM CHECK (V2 - TARGET 80% + MATRIX OTOMATIS) ===")
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"✅ GPU Terdeteksi: {gpus[0].name}")
    tf.config.experimental.set_memory_growth(gpus[0], True)
else:
    print("❌ PERINGATAN: GPU Tidak terdeteksi!")

# Hyperparameter
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS_PHASE_1 = 10  
EPOCHS_PHASE_2 = 40  

# Path Dataset
BASE_DIR = "./AoL AI dataset"  # Sesuaikan folder Anda
TRAIN_DIR = os.path.join(BASE_DIR, "train")
VAL_DIR = os.path.join(BASE_DIR, "val")

if not os.path.exists(TRAIN_DIR):
    raise FileNotFoundError("❌ Folder 'dataset/train' tidak ditemukan!")

# ==========================================
# 2. DATA PREPARATION
# ==========================================
print("\n=== PERSIAPAN DATA ===")

train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0,
    zoom_range=0.1,
    horizontal_flip=True,
    vertical_flip=True,
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
    class_mode='categorical', shuffle=True, seed=SEED
)

val_generator = val_datagen.flow_from_directory(
    VAL_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
    class_mode='categorical', shuffle=False
)

# Class Weights
print("Menghitung Class Weights...")
y_train = train_generator.classes
classes = np.unique(y_train)
weights = compute_class_weight(class_weight='balanced', classes=classes, y=y_train)
class_weights = {int(i): float(w) for i, w in zip(classes, weights)}

# ==========================================
# 3. BUILD MODEL (EfficientNetB0)
# ==========================================
print("\n=== MEMBANGUN MODEL ===")

def build_model(num_classes):
    base_model = EfficientNetB0(
        include_top=False,
        weights='imagenet',
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)
    )
    base_model.trainable = False 

    inputs = layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x) 
    
    x = layers.Dense(512, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    model = models.Model(inputs, outputs)
    return model, base_model

model, base_model = build_model(train_generator.num_classes)

checkpoint = ModelCheckpoint(
    'best_model_v2.h5', monitor='val_accuracy', save_best_only=True, mode='max', verbose=1
)
early_stop = EarlyStopping(
    monitor='val_loss', patience=8, restore_best_weights=True, verbose=1
)
reduce_lr = ReduceLROnPlateau(
    monitor='val_loss', factor=0.2, patience=4, min_lr=1e-7, verbose=1
)

# ==========================================
# 4. TRAINING TAHAP 1 (Head Only)
# ==========================================
print("\n🚀 PHASE 1: Training Head (10 Epochs)...")
model.compile(
    optimizer=optimizers.Adam(learning_rate=1e-3),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history_1 = model.fit(
    train_generator,
    epochs=EPOCHS_PHASE_1,
    validation_data=val_generator,
    callbacks=[checkpoint, early_stop, reduce_lr],
    class_weight=class_weights
)

# ==========================================
# 5. TRAINING TAHAP 2 (Fine Tuning)
# ==========================================
print("\n🔓 PHASE 2: Fine Tuning (Mengejar 80%)...")

base_model.trainable = True
fine_tune_at = len(base_model.layers) - 100
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

model.compile(
    optimizer=optimizers.Adam(learning_rate=1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history_2 = model.fit(
    train_generator,
    epochs=EPOCHS_PHASE_1 + EPOCHS_PHASE_2,
    initial_epoch=history_1.epoch[-1] + 1,
    validation_data=val_generator,
    callbacks=[checkpoint, early_stop, reduce_lr],
    class_weight=class_weights
)

# ==========================================
# 6. EVALUASI, PLOTTING & MATRIX
# ==========================================
print("\n=== EVALUASI DAN VISUALISASI ===")

# --- A. Grafik Training ---
acc = history_1.history['accuracy'] + history_2.history['accuracy']
val_acc = history_1.history['val_accuracy'] + history_2.history['val_accuracy']
loss = history_1.history['loss'] + history_2.history['loss']
val_loss = history_1.history['val_loss'] + history_2.history['val_loss']

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(acc, label='Training Accuracy')
plt.plot(val_acc, label='Validation Accuracy')
plt.plot([EPOCHS_PHASE_1-1, EPOCHS_PHASE_1-1], plt.ylim(), label='Start Fine Tuning', linestyle='--')
plt.legend(loc='lower right')
plt.title('Accuracy')

plt.subplot(1, 2, 2)
plt.plot(loss, label='Training Loss')
plt.plot(val_loss, label='Validation Loss')
plt.plot([EPOCHS_PHASE_1-1, EPOCHS_PHASE_1-1], plt.ylim(), label='Start Fine Tuning', linestyle='--')
plt.legend(loc='upper right')
plt.title('Loss')
plt.savefig('training_graph_v2.png')
print("✅ Grafik training disimpan: training_graph_v2.png")

# --- B. Confusion Matrix & Report ---
print("⏳ Membuat Confusion Matrix (Mohon tunggu)...")
val_generator.reset() 
preds = model.predict(val_generator, verbose=1)
y_pred = np.argmax(preds, axis=1)
y_true = val_generator.classes
class_names = list(val_generator.class_indices.keys())

# Report Text
report_str = classification_report(y_true, y_pred, target_names=class_names)
print("\nClassification Report:\n", report_str)

# Gambar Matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=class_names, yticklabels=class_names)
plt.xlabel('Prediksi Model')
plt.ylabel('Kenyataan (Actual)')
plt.title('Confusion Matrix - Hasil Training V2')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('confusion_matrix_v2.png')
print("✅ Confusion Matrix disimpan: confusion_matrix_v2.png")

# ==========================================
# 7. EXPORT FILES
# ==========================================
print("\n=== EXPORTING FILES ===")

# 1. App Model (.h5)
model_h5_name = "penyakit_kulit.h5"
model.save(model_h5_name) 
print(f"✅ [APP FILE] Model disimpan: {model_h5_name}")

# 2. Training Report (.json)
history_dict = {'accuracy': acc, 'val_accuracy': val_acc, 'loss': loss, 'val_loss': val_loss}
with open("training_report.json", "w") as f:
    json.dump(history_dict, f)
print("✅ [REPORT] History disimpan: training_report.json")

# 3. Architecture (.json)
with open("model_architecture.json", "w") as f:
    f.write(model.to_json())
print("✅ [ARCH] Arsitektur disimpan: model_architecture.json")

# 4. TFLite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
with open("penyakit_kulit.tflite", "wb") as f:
    f.write(converter.convert())
print("✅ [MOBILE] TFLite disimpan: penyakit_kulit.tflite")

print("\n🎉 SEMUA PROSES SELESAI! Cek folder proyek Anda.")