"""
Prediction module for the FastAPI backend with optimized model loading.
Loads trained models and provides prediction functionality with lazy loading and TF-Lite support.
"""

import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
import warnings
import asyncio
from functools import lru_cache
import time
import logging
warnings.filterwarnings('ignore')

from .preprocess import preprocess_dataframe

logger = logging.getLogger(__name__)


def convert_keras_to_tflite(model_path, tflite_path=None):
    """
    Convert a Keras model to TensorFlow Lite format for faster inference.
    
    Args:
        model_path (str): Path to the Keras model file
        tflite_path (str): Path to save the TF-Lite model (optional)
        
    Returns:
        str: Path to the converted TF-Lite model
    """
    if tflite_path is None:
        tflite_path = model_path.replace('.h5', '.tflite')
    
    try:
        # Load the Keras model
        model = keras.models.load_model(model_path)
        
        # Convert to TensorFlow Lite
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        
        # Convert the model
        tflite_model = converter.convert()
        
        # Save the model
        with open(tflite_path, 'wb') as f:
            f.write(tflite_model)
        
        logger.info(f"Successfully converted model to TF-Lite format: {tflite_path}")
        return tflite_path
        
    except Exception as e:
        logger.error(f"Error converting model to TF-Lite: {e}")
        raise


class InsiderThreatPredictor:
    """Predictor class for insider threat detection with optimized loading."""
    
    def __init__(self, model_path="../model/lstm_model.h5", use_tflite=False, lazy_load=True):
        """
        Initialize the predictor with a trained model.
        
        Args:
            model_path (str): Path to the trained model file
            use_tflite (bool): Whether to use TensorFlow Lite for faster inference
            lazy_load (bool): Whether to load model only when first prediction is made
        """
        self.model_path = model_path
        self.tflite_path = model_path.replace('.h5', '.tflite')
        self.use_tflite = use_tflite
        self.lazy_load = lazy_load
        self.model = None
        self.tflite_interpreter = None
        self.model_loaded = False
        self.load_time = None
        
        if not lazy_load:
            self.load_model()
    
    def load_model(self):
        """Load the trained LSTM model with optimization."""
        if self.model_loaded:
            return
            
        start_time = time.time()
        
        try:
            if self.use_tflite and os.path.exists(self.tflite_path):
                # Load TensorFlow Lite model for faster inference
                self.tflite_interpreter = tf.lite.Interpreter(model_path=self.tflite_path)
                self.tflite_interpreter.allocate_tensors()
                self.model_loaded = True
                logger.info(f"Successfully loaded TF-Lite model from {self.tflite_path}")
                
            elif os.path.exists(self.model_path):
                # Load standard Keras model
                self.model = keras.models.load_model(self.model_path)
                self.model_loaded = True
                logger.info(f"Successfully loaded model from {self.model_path}")
                
            else:
                logger.warning(f"Model file not found at {self.model_path}")
                logger.info("Creating a dummy model for testing purposes")
                self.model = self._create_dummy_model()
                self.model_loaded = True
                
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            logger.info("Creating a dummy model for testing purposes")
            self.model = self._create_dummy_model()
            self.model_loaded = True
        
        self.load_time = time.time() - start_time
        logger.info(f"Model loading took {self.load_time:.2f} seconds")
    
    async def load_model_async(self):
        """Asynchronously load the model."""
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self.load_model)
    
    def _create_dummy_model(self):
        """Create a dummy model for testing when real model is not available."""
        try:
            model = keras.Sequential([
                keras.layers.Input(shape=(50, 6)),  # sequence_length=50, n_features=6
                keras.layers.LSTM(64, return_sequences=False),
                keras.layers.Dense(32, activation='relu'),
                keras.layers.Dense(1, activation='sigmoid')
            ])
            
            model.compile(
                optimizer='adam',
                loss='binary_crossentropy',
                metrics=['accuracy']
            )
            
            print("Created dummy model for testing")
            return model
            
        except Exception as e:
            print(f"Error creating dummy model: {e}")
            return None
    
    def _predict_with_tflite(self, sequences):
        """Make predictions using TensorFlow Lite model."""
        input_details = self.tflite_interpreter.get_input_details()
        output_details = self.tflite_interpreter.get_output_details()
        
        predictions = []
        for sequence in sequences:
            # Reshape sequence for TF-Lite input
            input_data = sequence.reshape(1, *sequence.shape).astype(np.float32)
            
            # Set input tensor
            self.tflite_interpreter.set_tensor(input_details[0]['index'], input_data)
            
            # Run inference
            self.tflite_interpreter.invoke()
            
            # Get output
            output_data = self.tflite_interpreter.get_tensor(output_details[0]['index'])
            predictions.append(output_data[0][0])
        
        return np.array(predictions)
    
    def predict_from_df(self, df):
        """
        Predict insider threat scores from a pandas DataFrame.
        
        Args:
            df (pd.DataFrame): Input dataframe with user activity data
            
        Returns:
            dict: Dictionary containing prediction results
        """
        # Lazy load model if not already loaded
        if not self.model_loaded:
            self.load_model()
        
        if not self.model_loaded:
            raise ValueError("Model could not be loaded")
        
        try:
            # Preprocess the dataframe
            preprocessed_data = preprocess_dataframe(df)
            
            # Get sequences and user IDs
            sequences = preprocessed_data['sequences']
            user_ids = preprocessed_data['user_ids']
            
            # Make predictions using appropriate model
            if self.use_tflite and self.tflite_interpreter is not None:
                predictions = self._predict_with_tflite(sequences)
            else:
                predictions = self.model.predict(sequences, verbose=0)
            
            # Flatten predictions if needed
            if predictions.ndim > 1:
                predictions = predictions.flatten()
            
            # Create results dictionary
            results = {
                'user_scores': {},
                'global_summary': {},
                'top_risky_users': [],
                'prediction_metadata': {
                    'total_users': len(user_ids),
                    'model_confidence': float(np.mean(predictions)),
                    'risk_distribution': {
                        'low_risk': int(np.sum(predictions < 0.3)),
                        'medium_risk': int(np.sum((predictions >= 0.3) & (predictions < 0.7))),
                        'high_risk': int(np.sum(predictions >= 0.7))
                    }
                }
            }
            
            # Assign scores to users
            for i, user_id in enumerate(user_ids):
                score = float(predictions[i])
                risk_level = self._get_risk_level(score)
                
                results['user_scores'][user_id] = {
                    'risk_score': score,
                    'risk_level': risk_level,
                    'confidence': self._get_confidence_level(score)
                }
            
            # Sort users by risk score
            sorted_users = sorted(results['user_scores'].items(), 
                                key=lambda x: x[1]['risk_score'], reverse=True)
            
            # Get top risky users (top 10 or all if less than 10)
            top_count = min(10, len(sorted_users))
            results['top_risky_users'] = [
                {
                    'user_id': user_id,
                    'risk_score': user_data['risk_score'],
                    'risk_level': user_data['risk_level']
                }
                for user_id, user_data in sorted_users[:top_count]
            ]
            
            # Global summary
            results['global_summary'] = {
                'average_risk_score': float(np.mean(predictions)),
                'max_risk_score': float(np.max(predictions)),
                'min_risk_score': float(np.min(predictions)),
                'high_risk_users_count': results['prediction_metadata']['risk_distribution']['high_risk'],
                'medium_risk_users_count': results['prediction_metadata']['risk_distribution']['medium_risk'],
                'low_risk_users_count': results['prediction_metadata']['risk_distribution']['low_risk'],
                'total_users_analyzed': len(user_ids)
            }
            
            return results
            
        except Exception as e:
            print(f"Error in prediction: {e}")
            raise ValueError(f"Prediction failed: {str(e)}")
    
    def _get_risk_level(self, score):
        """
        Convert risk score to risk level.
        
        Args:
            score (float): Risk score between 0 and 1
            
        Returns:
            str: Risk level
        """
        if score < 0.3:
            return "Low"
        elif score < 0.7:
            return "Medium"
        else:
            return "High"
    
    def _get_confidence_level(self, score):
        """
        Get confidence level based on how far the score is from 0.5.
        
        Args:
            score (float): Risk score between 0 and 1
            
        Returns:
            str: Confidence level
        """
        distance_from_middle = abs(score - 0.5)
        
        if distance_from_middle > 0.4:
            return "High"
        elif distance_from_middle > 0.2:
            return "Medium"
        else:
            return "Low"
    
    def get_model_info(self):
        """
        Get information about the loaded model.
        
        Returns:
            dict: Model information
        """
        info = {
            "model_path": self.model_path,
            "model_exists": os.path.exists(self.model_path),
            "model_loaded": self.model_loaded,
            "use_tflite": self.use_tflite,
            "lazy_load": self.lazy_load,
            "load_time": self.load_time
        }
        
        if self.model_loaded:
            try:
                if self.use_tflite and self.tflite_interpreter is not None:
                    info.update({
                        "model_type": "TensorFlow Lite",
                        "tflite_path": self.tflite_path,
                        "tflite_exists": os.path.exists(self.tflite_path)
                    })
                elif self.model is not None:
                    info.update({
                        "input_shape": str(self.model.input_shape),
                        "output_shape": str(self.model.output_shape),
                        "total_params": self.model.count_params(),
                        "model_type": "LSTM" if any("lstm" in layer.name.lower() for layer in self.model.layers) else "Unknown"
                    })
            except Exception as e:
                info["error"] = str(e)
        else:
            info["error"] = "Model not loaded"
        
        return info


def predict_from_csv(csv_path):
    """
    Predict insider threat scores from a CSV file.
    
    Args:
        csv_path (str): Path to the CSV file
        
    Returns:
        dict: Prediction results
    """
    try:
        # Read CSV file
        df = pd.read_csv(csv_path)
        
        # Initialize predictor
        predictor = InsiderThreatPredictor()
        
        # Make predictions
        results = predictor.predict_from_df(df)
        
        return results
        
    except Exception as e:
        raise ValueError(f"Prediction from CSV failed: {str(e)}")


def predict_from_dataframe(df):
    """
    Predict insider threat scores from a pandas DataFrame.
    
    Args:
        df (pd.DataFrame): Input dataframe
        
    Returns:
        dict: Prediction results
    """
    try:
        # Initialize predictor
        predictor = InsiderThreatPredictor()
        
        # Make predictions
        results = predictor.predict_from_df(df)
        
        return results
        
    except Exception as e:
        raise ValueError(f"Prediction from DataFrame failed: {str(e)}")


# Example usage and testing
if __name__ == "__main__":
    # Test with sample data
    sample_data = {
        'date': [
            '01/01/2020 09:00:00', '01/01/2020 09:15:00', '01/01/2020 09:30:00',
            '01/01/2020 10:00:00', '01/01/2020 10:15:00', '01/01/2020 10:30:00',
            '01/01/2020 11:00:00', '01/01/2020 11:15:00', '01/01/2020 11:30:00'
        ],
        'user': [
            'USER001', 'USER001', 'USER001',
            'USER002', 'USER002', 'USER002',
            'USER003', 'USER003', 'USER003'
        ],
        'action_type': [
            'Logon', 'file_access', 'Logoff',
            'Logon', 'file_access', 'Logoff',
            'Logon', 'file_access', 'Logoff'
        ],
        'resource': [
            'PC-001', 'document.pdf', 'PC-001',
            'PC-002', 'sensitive.pdf', 'PC-002',
            'PC-003', 'report.pdf', 'PC-003'
        ],
        'success_flag': [1, 1, 1, 1, 1, 1, 1, 1, 1]
    }
    
    df = pd.DataFrame(sample_data)
    
    try:
        # Test prediction
        predictor = InsiderThreatPredictor()
        results = predictor.predict_from_df(df)
        
        print("Test prediction successful!")
        print(f"Total users analyzed: {results['global_summary']['total_users_analyzed']}")
        print(f"Average risk score: {results['global_summary']['average_risk_score']:.3f}")
        print(f"High risk users: {results['global_summary']['high_risk_users_count']}")
        
        print("\nTop risky users:")
        for user in results['top_risky_users'][:3]:
            print(f"  {user['user_id']}: {user['risk_score']:.3f} ({user['risk_level']})")
            
    except Exception as e:
        print(f"Test failed: {e}")
