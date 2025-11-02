
# Data downloaded from Kaggle contain images (training_set data)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import cv2
from imutils import paths

def load_and_preprocess_images(benign, img_size=(224, 224)):
    """
    Load and preprocess images from directory
    """
    print(f"Loading images from:{benign}")
    
    # Get all image paths
    image_paths = list(paths.list_images(benign))
    print(f"Found {len(image_paths)} images")
    
    images = []
    labels = []  # All benign (0)
    
    for image_path in image_paths:
        try:
            # Load image
            image = cv2.imread(benign)
            if image is None:
                continue
                
            # Resize and normalize
            image = cv2.resize(image, img_size)
            image = image.astype("float32") / 255.0
            
            images.append(image)
            labels.append(0)  # Benign class
            
        except Exception as e:
            print(f"Error loading {benign}: {str(e)}")
            continue
    
    return np.array(images), np.array(labels)

def create_cnn_model(input_shape=(224, 224, 3), num_classes=1):
    """
    Create a CNN model for binary classification
    """
    model = keras.Sequential([
        # First convolutional block
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        layers.MaxPooling2D((2, 2)),
        
        # Second convolutional block
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Third convolutional block
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Fourth convolutional block
        layers.Conv2D(256, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Classifier
        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='sigmoid')  # Sigmoid for binary classification
    ])
    
    return model

def plot_training_history(history):
    """
    Plot training history
    """
    plt.figure(figsize=(12, 4))
    
    # Plot accuracy
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    # Plot loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.tight_layout()
    plt.show()

def main():
    # Configuration
    DATA_PATH = r"C:\Users\Xscylvar\Desktop\training_set\benign"
    IMG_SIZE = (224, 224)
    BATCH_SIZE = 32
    EPOCHS = 50
    
    # Check if path exists
    if not os.path.exists(DATA_PATH):
        print(f"Error: Path {DATA_PATH} does not exist!")
        return
    
    # 1. Load and preprocess data
    print("Step 1: Loading and preprocessing images...")
    X, y = load_and_preprocess_images(DATA_PATH, IMG_SIZE)
    
    if len(X) == 0:
        print("No images found! Please check the path and file formats.")
        return
    
    print(f"Loaded {len(X)} images with shape {X[0].shape}")
    
    # 2. Split data (since we only have benign, we'll create a validation set)
    print("\nStep 2: Splitting data...")
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training set: {X_train.shape[0]} images")
    print(f"Validation set: {X_val.shape[0]} images")
    
    # 3. Data augmentation
    print("\nStep 3: Setting up data augmentation...")
    train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2,
        shear_range=0.2,
        fill_mode='nearest'
    )
    
    # 4. Create and compile model
    print("\nStep 4: Creating model...")
    model = create_cnn_model(IMG_SIZE + (3,))
    
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    print(model.summary())
    
    # 5. Train model
    print("\nStep 5: Training model...")
    
    # Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(factor=0.2, patience=5),
        keras.callbacks.ModelCheckpoint(
            'best_benign_model.h5',
            save_best_only=True,
            monitor='val_accuracy'
        )
    ]
    
    history = model.fit(
        train_datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
        steps_per_epoch=len(X_train) // BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=1
    )
    
    # 6. Evaluate model
    print("\nStep 6: Evaluating model...")
    train_loss, train_accuracy = model.evaluate(X_train, y_train, verbose=0)
    val_loss, val_accuracy = model.evaluate(X_val, y_val, verbose=0)
    
    print(f"Training Accuracy: {train_accuracy:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.4f}")
    print(f"Training Loss: {train_loss:.4f}")
    print(f"Validation Loss: {val_loss:.4f}")
    
    # 7. Plot training history
    plot_training_history(history)
    
    # 8. Save the final model
    model.save('breast_cancer_benign_classifier.h5')
    print("\nModel saved as 'breast_cancer_benign_classifier.h5'")
    
    # 9. Make predictions on validation set
    predictions = model.predict(X_val)
    predicted_classes = (predictions > 0.5).astype("int32")
    
    print("\nValidation Set Predictions:")
    print(f"Actual classes: {y_val[:10]}")
    print(f"Predicted classes: {predicted_classes.flatten()[:10]}")
    print(f"Prediction probabilities: {predictions.flatten()[:10]}")

# Alternative: Using Transfer Learning with Pre-trained Model
def create_transfer_learning_model():
    """
    Alternative approach using transfer learning
    """
    base_model = tf.keras.applications.MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(224, 224, 3)
    )
    
    base_model.trainable = False  # Freeze base model
    
    model = keras.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model

if __name__ == "__main__":
    # Check GPU availability
    physical_devices = tf.config.list_physical_devices('GPU')
    if len(physical_devices) > 0:
        print("GPU is available!")
    else:
        print("Using CPU")
    
    main()