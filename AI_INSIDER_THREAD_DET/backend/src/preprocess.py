"""
Preprocessing module for the FastAPI backend.
Mirrors the preprocessing functionality from model_training.utils for real-time prediction.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import pickle
import os
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')


class RealTimePreprocessor:
    """Real-time preprocessor for insider threat detection."""
    
    def __init__(self, model_dir="../model"):
        """
        Initialize the preprocessor with saved artifacts.
        
        Args:
            model_dir (str): Directory containing saved preprocessing artifacts
        """
        self.model_dir = model_dir
        self.sequence_length = 50
        self.max_features = 1000
        self.label_encoders = {}
        self.scalers = {}
        self.load_preprocessing_artifacts()
        
    def load_preprocessing_artifacts(self):
        """Load saved preprocessing artifacts."""
        try:
            # Check if artifacts exist
            artifacts_exist = all([
                os.path.exists(os.path.join(self.model_dir, 'label_encoders.pkl')),
                os.path.exists(os.path.join(self.model_dir, 'scalers.pkl')),
                os.path.exists(os.path.join(self.model_dir, 'preprocessing_params.pkl'))
            ])
            
            if artifacts_exist:
                # Load label encoders
                with open(os.path.join(self.model_dir, 'label_encoders.pkl'), 'rb') as f:
                    self.label_encoders = pickle.load(f)
                
                # Load scalers
                with open(os.path.join(self.model_dir, 'scalers.pkl'), 'rb') as f:
                    self.scalers = pickle.load(f)
                
                # Load preprocessing parameters
                with open(os.path.join(self.model_dir, 'preprocessing_params.pkl'), 'rb') as f:
                    params = pickle.load(f)
                    self.sequence_length = params.get('sequence_length', 50)
                    self.max_features = params.get('max_features', 1000)
                
                print("Successfully loaded preprocessing artifacts")
            else:
                print("Preprocessing artifacts not found. Using default parameters.")
                self._initialize_default_artifacts()
            
        except Exception as e:
            print(f"Warning: Could not load preprocessing artifacts: {e}")
            print("Using default preprocessing parameters")
            self._initialize_default_artifacts()
    
    def _initialize_default_artifacts(self):
        """Initialize default preprocessing artifacts when saved artifacts are not available."""
        from sklearn.preprocessing import LabelEncoder
        
        # Initialize default label encoders
        self.label_encoders = {
            'action_type': LabelEncoder(),
            'resource': LabelEncoder()
        }
        
        # Initialize default scalers
        self.scalers = {
            'numerical': StandardScaler()
        }
        
        # Set default parameters
        self.sequence_length = 50
        self.max_features = 1000
        
        # Fit default encoders with common values
        common_actions = ['Logon', 'Logoff', 'file_access', 'ldap_query', 'email_send']
        common_resources = [f'PC-{i:03d}' for i in range(1, 101)] + [f'file_{i}.pdf' for i in range(1, 101)]
        
        self.label_encoders['action_type'].fit(common_actions + ['<UNK>'])
        self.label_encoders['resource'].fit(common_resources + ['<UNK>'])
        
        print("Initialized default preprocessing artifacts")
            
    def validate_dataframe(self, df):
        """
        Validate that the dataframe has the required columns.
        
        Args:
            df (pd.DataFrame): Input dataframe
            
        Returns:
            bool: True if valid, False otherwise
        """
        required_columns = ['date', 'user', 'action_type', 'resource', 'success_flag']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            print(f"Missing required columns: {missing_columns}")
            return False
        
        return True
    
    def standardize_dataframe(self, df):
        """
        Standardize the dataframe to match training data format.
        
        Args:
            df (pd.DataFrame): Input dataframe
            
        Returns:
            pd.DataFrame: Standardized dataframe
        """
        # Create a copy to avoid modifying the original
        df_std = df.copy()
        
        # Ensure timestamp column exists
        if 'timestamp' not in df_std.columns:
            try:
                df_std['timestamp'] = pd.to_datetime(df_std['date'], format='%m/%d/%Y %H:%M:%S')
            except:
                try:
                    df_std['timestamp'] = pd.to_datetime(df_std['date'])
                except:
                    print("Warning: Could not parse date column, using current timestamp")
                    df_std['timestamp'] = pd.Timestamp.now()
        
        # Add user_id column
        if 'user_id' not in df_std.columns:
            df_std['user_id'] = df_std['user']
        
        # Ensure success_flag is numeric
        if 'success_flag' in df_std.columns:
            df_std['success_flag'] = pd.to_numeric(df_std['success_flag'], errors='coerce').fillna(1)
        else:
            df_std['success_flag'] = 1
        
        return df_std
    
    def create_user_sequences(self, df):
        """
        Convert raw logs into sequences per user for prediction.
        
        Args:
            df (pd.DataFrame): Standardized dataframe
            
        Returns:
            dict: Dictionary mapping user_id to sequences
        """
        user_sequences = {}
        unique_users = df['user_id'].unique()
        
        for user_id in unique_users:
            user_data = df[df['user_id'] == user_id].copy()
            
            if len(user_data) < 1:  # Skip users with no activities
                continue
                
            # Create sequence features
            sequence = self._create_sequence_features(user_data)
            
            if sequence is not None:
                user_sequences[user_id] = sequence
        
        return user_sequences
    
    def _create_sequence_features(self, user_data):
        """
        Create feature sequence for a single user.
        
        Args:
            user_data (pd.DataFrame): User's activity data
            
        Returns:
            np.array: Feature sequence or None if error
        """
        try:
            # Sort by timestamp
            user_data = user_data.sort_values('timestamp')
            
            # Create time-based features
            user_data['hour'] = user_data['timestamp'].dt.hour
            user_data['day_of_week'] = user_data['timestamp'].dt.dayofweek
            user_data['day_of_month'] = user_data['timestamp'].dt.day
            
            # Encode categorical features
            action_encoded = self._encode_categorical(user_data['action_type'].values, 'action_type')
            resource_encoded = self._encode_categorical(user_data['resource'].values, 'resource')
            
            # Create feature matrix
            features = []
            for i in range(len(user_data)):
                feature_vector = [
                    user_data.iloc[i]['hour'],
                    user_data.iloc[i]['day_of_week'],
                    user_data.iloc[i]['day_of_month'],
                    user_data.iloc[i]['success_flag'],
                    action_encoded[i],
                    resource_encoded[i]
                ]
                features.append(feature_vector)
            
            # Pad or truncate to fixed length
            if len(features) > self.sequence_length:
                features = features[-self.sequence_length:]  # Take last N activities
            else:
                # Pad with zeros
                padding_length = self.sequence_length - len(features)
                padding = [[0] * 6 for _ in range(padding_length)]
                features = padding + features
            
            return np.array(features, dtype=np.float32)
            
        except Exception as e:
            print(f"Error creating sequence for user: {e}")
            return None
    
    def _encode_categorical(self, values, feature_name):
        """
        Encode categorical features using saved label encoders.
        
        Args:
            values (array): Categorical values
            feature_name (str): Name of the feature
            
        Returns:
            array: Encoded values
        """
        if feature_name not in self.label_encoders:
            # Create a simple encoding for unseen features
            unique_values = np.unique(values)
            encoded_values = [hash(str(val)) % self.max_features for val in values]
            return encoded_values
        
        # Handle unseen values
        encoded_values = []
        for value in values:
            try:
                encoded_values.append(self.label_encoders[feature_name].transform([value])[0])
            except ValueError:
                # Handle unknown values
                if '<UNK>' in self.label_encoders[feature_name].classes_:
                    encoded_values.append(self.label_encoders[feature_name].transform(['<UNK>'])[0])
                else:
                    encoded_values.append(0)  # Default to first class
        
        return encoded_values
    
    def preprocess_for_prediction(self, df):
        """
        Complete preprocessing pipeline for real-time prediction.
        
        Args:
            df (pd.DataFrame): Input dataframe with user activity data
            
        Returns:
            dict: Dictionary with processed sequences and metadata
        """
        # Validate input
        if not self.validate_dataframe(df):
            raise ValueError("Invalid dataframe format")
        
        # Standardize dataframe
        df_std = self.standardize_dataframe(df)
        
        # Create user sequences
        user_sequences = self.create_user_sequences(df_std)
        
        if not user_sequences:
            raise ValueError("No valid sequences created from the data")
        
        # Convert to arrays and scale
        user_ids = list(user_sequences.keys())
        sequences = np.array([user_sequences[user_id] for user_id in user_ids])
        
        # Scale numerical features (first 4 features are numerical)
        if 'numerical' in self.scalers:
            # Reshape for scaling
            sequences_reshaped = sequences.reshape(-1, sequences.shape[-1])
            
            # Scale numerical features (first 4 columns)
            sequences_reshaped[:, :4] = self.scalers['numerical'].transform(sequences_reshaped[:, :4])
            
            # Reshape back
            sequences = sequences_reshaped.reshape(sequences.shape)
        
        return {
            'sequences': sequences,
            'user_ids': user_ids,
            'n_users': len(user_ids),
            'sequence_length': self.sequence_length,
            'n_features': 6
        }


def preprocess_csv_file(file_path):
    """
    Preprocess a CSV file for prediction.
    
    Args:
        file_path (str): Path to the CSV file
        
    Returns:
        dict: Preprocessed data ready for model prediction
    """
    try:
        # Read CSV file
        df = pd.read_csv(file_path)
        print(f"Loaded CSV with {len(df)} rows and {len(df.columns)} columns")
        
        # Initialize preprocessor
        preprocessor = RealTimePreprocessor()
        
        # Preprocess data
        result = preprocessor.preprocess_for_prediction(df)
        
        print(f"Preprocessed data for {result['n_users']} users")
        return result
        
    except Exception as e:
        print(f"Error preprocessing CSV file: {e}")
        raise


def preprocess_dataframe(df):
    """
    Preprocess a pandas DataFrame for prediction.
    
    Args:
        df (pd.DataFrame): Input dataframe
        
    Returns:
        dict: Preprocessed data ready for model prediction
    """
    try:
        print(f"Preprocessing DataFrame with {len(df)} rows and {len(df.columns)} columns")
        
        # Initialize preprocessor
        preprocessor = RealTimePreprocessor()
        
        # Preprocess data
        result = preprocessor.preprocess_for_prediction(df)
        
        print(f"Preprocessed data for {result['n_users']} users")
        return result
        
    except Exception as e:
        print(f"Error preprocessing DataFrame: {e}")
        raise


# Example usage and testing
if __name__ == "__main__":
    # Test with sample data
    sample_data = {
        'date': ['01/01/2020 09:00:00', '01/01/2020 09:15:00', '01/01/2020 09:30:00'],
        'user': ['USER001', 'USER001', 'USER002'],
        'action_type': ['Logon', 'file_access', 'Logon'],
        'resource': ['PC-001', 'document.pdf', 'PC-002'],
        'success_flag': [1, 1, 1]
    }
    
    df = pd.DataFrame(sample_data)
    
    try:
        result = preprocess_dataframe(df)
        print(f"Test successful: {result['n_users']} users processed")
        print(f"Sequence shape: {result['sequences'].shape}")
    except Exception as e:
        print(f"Test failed: {e}")
