import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import Input
import pandas as pd


# === Configuration ===
DATA_PATH = '../data/images/'
MODEL_PATH = '../models/waste_cnn_model.keras'
HISTORY_PATH = '../models/training_history.pkl'
PLOT_PATH = '../models/accuracy_plot.png'
IMG_HEIGHT, IMG_WIDTH = 128, 128
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 0.001

# === Load and Preprocess Data ===
def load_data(path):
    datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2,
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.2,
        horizontal_flip=True
    )
    train = datagen.flow_from_directory(
        path,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training',
        shuffle=True
    )
    val = datagen.flow_from_directory(
        path,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        shuffle=False
    )
    return train, val

# === Build CNN Model ===
def build_model(input_shape, num_classes):
    model = Sequential([
        Input(shape=input_shape),
        Conv2D(32, (3,3), activation='relu'),
        MaxPooling2D(2,2),
        Conv2D(64, (3,3), activation='relu'),
        MaxPooling2D(2,2),
        Flatten(),
        Dropout(0.5),
        Dense(64, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])
    return model

def plot_class_accuracy(report_dict, save_path='../models/class_recall_plot.png'):
    class_recalls = {
        label: metrics['recall']
        for label, metrics in report_dict.items()
        if isinstance(metrics, dict)  # skip 'accuracy', etc.
    }
    sorted_items = sorted(class_recalls.items(), key=lambda x: x[1])
    classes = [item[0] for item in sorted_items]
    values = [item[1] for item in sorted_items]

    plt.figure(figsize=(12, 6))
    plt.barh(classes, values)
    plt.xlabel('Recall')
    plt.title('Per-Class Recall (Accuracy)')
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"📊 Per-class recall plot saved to: {save_path}")
    plt.show()
# === Plot and Save Accuracy Graph ===
def plot_accuracy(history, save_path=None):
    plt.plot(history['accuracy'], label='Train Accuracy')
    plt.plot(history['val_accuracy'], label='Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Training vs Validation Accuracy')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
        print(f"📊 Accuracy plot saved to: {save_path}")
    else:
        plt.show()

# === Confusion Matrix and Report ===
def evaluate_model(model, val_gen):
    val_gen.reset()
    y_true = val_gen.classes
    y_pred = np.argmax(model.predict(val_gen), axis=1)
    labels = list(val_gen.class_indices.keys())

    # === Confusion Matrix ===
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig('../models/confusion_matrix.png')
    plt.show()


    # === Classification Report ===
    print("📝 Classification Report:")
    report = classification_report(y_true, y_pred, target_names=labels, output_dict=True)
    print(classification_report(y_true, y_pred, target_names=labels))

    # === Save to CSV ===
    import pandas as pd
    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv("../models/classification_report.csv")
    print("📁 Classification report saved to: ../models/classification_report.csv")
    
    plot_class_accuracy(report)




# === Main Flow ===
if __name__ == "__main__":
    print("📦 Loading data...")
    train_gen, val_gen = load_data(DATA_PATH)

    print("🧠 Building model...")
    model = build_model((IMG_HEIGHT, IMG_WIDTH, 3), train_gen.num_classes)

    print("🚀 Training model...")
    model.compile(optimizer=Adam(learning_rate=LEARNING_RATE), loss='categorical_crossentropy', metrics=['accuracy'])
    history = model.fit(train_gen, epochs=EPOCHS, validation_data=val_gen)

    print("💾 Saving model to:", MODEL_PATH)
    model.save(MODEL_PATH)

    # === Save training history ===
    with open(HISTORY_PATH, 'wb') as f:
        pickle.dump(history.history, f)
        print(f"📁 Training history saved to: {HISTORY_PATH}")

    # === Save accuracy plot ===
    print("📈 Plotting and saving accuracy graph...")
    plot_accuracy(history.history, save_path=PLOT_PATH)

    # === Evaluate ===
    print("🔍 Evaluating model performance...")
    evaluate_model(model, val_gen)

    print("✅ Training complete.")
