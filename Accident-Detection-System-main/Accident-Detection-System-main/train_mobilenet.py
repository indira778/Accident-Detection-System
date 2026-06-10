import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import Adam

img_size = (224, 224)
batch_size = 16
epochs = 15  # can increase later

# ========================
# Data generators with augmentation
# ========================
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    r"D:\Accident-Detection-System-main\Accident-Detection-System-main\data\train",
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical'
)

val_generator = val_datagen.flow_from_directory(
    r"D:\Accident-Detection-System-main\Accident-Detection-System-main\data\val",
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical'
)

# ========================
# Transfer learning: MobileNetV2
# ========================
base_model = tf.keras.applications.MobileNetV2(weights='imagenet', include_top=False, input_shape=(224,224,3))
base_model.trainable = False  # freeze base

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.5)(x)
predictions = Dense(2, activation='softmax')(x)  # 2 classes

model = Model(inputs=base_model.input, outputs=predictions)
model.compile(optimizer=Adam(0.0001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

# ========================
# Train
# ========================
history = model.fit(
    train_generator,
    epochs=epochs,
    validation_data=val_generator
)

# ========================
# Save model
# ========================
model.save('cnn_mobilenet_model.h5')
print("✅ Model saved as cnn_mobilenet_model.h5")
