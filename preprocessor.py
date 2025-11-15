from io import BytesIO
import numpy as np
from PIL import Image
import tensorflow as tf
import logging

logger = logging.getLogger(__name__)

class ImagePreprocessor:
    """Handle image preprocessing for VGG16 - matching exact training preprocessing."""
    
    @staticmethod
    def preprocess(image_data: bytes) -> np.ndarray:
        """
        Preprocess image for VGG16 using the EXACT same preprocessing
        as the model training code. Returns float32 array required for TFLite.
        """
        try:
            # Load image from bytes
            image = Image.open(BytesIO(image_data))
            
            # Convert to RGB if necessary
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Resize to training size
            target_size = (256, 256)
            image = image.resize(target_size, Image.Resampling.LANCZOS)
            
            # Convert to numpy array as float32 (required for TFLite)
            img_array = np.array(image, dtype=np.float32)
            
            # Add batch dimension (shape becomes: 1, 256, 256, 3)
            img_array = np.expand_dims(img_array, axis=0)
            
            # VGG16 preprocessing (ImageNet normalization)
            img_array = tf.keras.applications.vgg16.preprocess_input(img_array)
            
            # Ensure output is float32 (critical for TFLite)
            img_array = img_array.astype(np.float32)
            
            logger.info(f"Image preprocessed. Shape: {img_array.shape}, dtype: {img_array.dtype}")
            return img_array
        
        except Exception as e:
            logger.error(f"Error preprocessing image: {str(e)}")
            raise
