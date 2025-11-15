import tensorflow as tf

model = tf.keras.models.load_model("resnet50_fine_tune_best_model.keras")

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]   # recommended
tflite_model = converter.convert()

with open("resnet50_model.tflite", "wb") as f:
    f.write(tflite_model)
