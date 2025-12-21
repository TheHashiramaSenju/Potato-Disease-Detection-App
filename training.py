import tensorflow as tf 
from tensorflow.keras import layers, models, optimizers, losses, metrics
import matplotlib.pyplot as plt 


# Dataset parameters
image_size = (256, 256)
batch_size = 32
channels = 3
epochs = 5


# Load dataset
dataset = tf.keras.preprocessing.image_dataset_from_directory(
    "PlantVillage",
    seed = 123,
    shuffle = True,
    image_size = image_size,
    batch_size = batch_size    
)


# Print class names
class_names = dataset.class_names
print(class_names)


print("Batch image sizes and classifications")


for image_batch, label_batch in dataset.take(1):
    print(image_batch[0].shape)


print(f"The length of dataset is {len(dataset)}")


print("Plotting the image as graph to visualize as images because it is a photonGrpahed")


plt.figure(figsize=(10, 10))
for image_batch, labels_batch in dataset.take(1):
    for i in range(12):
        ax = plt.subplot(3, 4, i + 1)
        plt.imshow(image_batch[i].numpy().astype("uint8"))
        plt.title(class_names[labels_batch[i]])
        plt.axis("off")


# Dataset splitting function
def get_dataset_partitions_tf(ds, train_split=0.8, val_split=0.1, test_split=0.1, shuffle=True, shuffle_size=10000):
    assert(train_split + test_split + val_split) == 1
    ds_size = len(ds)
    
    if shuffle:
        ds = ds.shuffle(shuffle_size, seed=12)
    
    train_size = int(train_split * ds_size)
    val_size = int(val_split * ds_size)
    
    train_ds = ds.take(train_size)
    val_ds = ds.skip(train_size).take(val_size)
    test_ds = ds.skip(train_size).skip(val_size)
    
    return train_ds, val_ds, test_ds


# Split into train/val/test
train_ds, val_ds, test_ds = get_dataset_partitions_tf(dataset)


print(len(train_ds))
print(len(val_ds))
print(len(test_ds))


# Cache and shuffle (NO prefetch on train_ds yet)
train_ds = train_ds.cache().shuffle(1000)
val_ds = val_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)
test_ds = test_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)


# Define preprocessing layers
resize_rescale = tf.keras.Sequential([
    layers.Resizing(*image_size),  # Star operator to unpack the tuple
    layers.Rescaling(1./255) 
])


# Define data augmentation
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2)
])


# Apply augmentation to train dataset and prefetch
train_ds = train_ds.map(
    lambda x, y : (data_augmentation(x, training=True), y)
).prefetch(buffer_size=tf.data.AUTOTUNE)


# Model parameters
input_shape = (batch_size, 256, 256, channels)
n_classes = 3


# Build model
model = models.Sequential([
    resize_rescale,
    layers.Conv2D(32, kernel_size = (3,3), activation='relu', input_shape=input_shape),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64,  kernel_size = (3,3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64,  kernel_size = (3,3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(n_classes, activation='softmax'),
])


model.build(input_shape=input_shape)
print("Model summary")
print()
print()
print(model.summary())


# Compile the model 
model.compile(
    optimizer = 'adam',
    loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
    metrics = ['accuracy']
)


# Train the model
history = model.fit(
    train_ds,
    batch_size = batch_size,
    validation_data = val_ds,
    verbose=1,
    epochs=5
)


# Save the model
model.save("plant_disease_model.keras")
print("Model saved successfully!")


# Get training history
acc = history.history['accuracy']
val_acc = history.history['val_accuracy']

loss = history.history['loss']
val_loss = history.history['val_loss']


# Plot training results
plt.figure(figsize=(8, 8))
plt.subplot(1,2,1)
plt.plot(range(epochs), acc, label='Training Accuracy')
plt.plot(range(epochs), val_acc, label = 'Validation Accuracy')
plt.legend(loc='lower_right')
plt.title('Training and validation accuracy')

plt.subplot(1, 2, 2)
plt.plot(range(epochs), loss, label='Training loss')
plt.plot(range(epochs), val_loss, label='Validation Loss')
plt.legend(loc='upper_right')
plt.title("Training and validation loss")
plt.show()

train_ds, val_ds, test_ds = get_dataset_partitions_tf(dataset)

print(len(train_ds))
print(len(val_ds))
print(len(test_ds))

train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=tf.data.AUTOTUNE)
val_ds = val_ds.cache().shuffle(1000).prefetch(buffer_size=tf.data.AUTOTUNE)
test_ds = test_ds.cache().shuffle(1000).prefetch(buffer_size=tf.data.AUTOTUNE)



resize_rescale = tf.keras.Sequential([
    layers.Resizing(*image_size),# star operator to unpack the tuple
    layers.Rescaling(1./255) 
])

data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2)
])

#applying augmentation to train dataset
train_ds = train_ds.map(
    lambda x, y : (data_augmentation(x, training=True), y)
).prefetch(buffer_size=tf.data.AUTOTUNE)

input_shape = (batch_size, 256, 256, channels)
n_classes = 3

model = models.Sequential([
    resize_rescale,
    layers.Conv2D(32, kernel_size = (3,3), activation='relu', input_shape=input_shape),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64,  kernel_size = (3,3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64,  kernel_size = (3,3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(n_classes, activation='softmax'),
])

model.build(input_shape=input_shape)
print("Model summary")
print()
print()
print(model.summary())

#compiling the model 
model.compile(
    optimizer = 'adam',
    loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
    metrics = ['accuracy']
)

history = model.fit(
    train_ds,
    batch_size = batch_size,
    validation_data = val_ds,
    verbose=1,
    epochs=50
)


model.save("plant_disease_model.keras")
print("Model saved successfully!")


acc = history.history['accuracy']
val_acc = history.history['val_accuracy']

loss = history.history['loss']
val_loss = history.history['val_loss']

plt.figure(figsize=(8, 8))
plt.subplot(1,2,1)
plt.plot(range(epochs), acc, label='Training Accuracy')
plt.plot(range(epochs), val_acc, label = 'Validation Accuracy')
plt.legend(loc='lower_right')
plt.title('Training and validation accuracy')

plt.subplot(1, 2, 2)
plt.plot(range(epochs), loss, label='Training loss')
plt.plot(range(epochs), val_loss, label='Validation Loss')
plt.legend(loc='upper_right')
plt.title("Training and validation loss")
plt.show()

