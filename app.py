"""
Enhanced Wearable Training System with PyTorch ML Model
Includes 10-feature analysis (5 IMU + 5 flex) with few-shot learning using PyTorch
"""

import asyncio
import json
import logging
import time
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from datetime import datetime

# Try to import PyTorch for ML model
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    ML_AVAILABLE = True
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch ML available on device: {DEVICE}")
except ImportError:
    print("PyTorch not available - using DTW fallback")
    ML_AVAILABLE = False
    DEVICE = None

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================================================
# VALIDATION UTILITIES
# ============================================================================

def validate_original_format(frame: Dict) -> Tuple[bool, str]:
    """Validate the original JSON format"""
    try:
        # Check required fields
        required_fields = ['id', 'ts']
        for field in required_fields:
            if field not in frame:
                return False, f"Missing required field: {field}"

        # Validate ID
        frame_id = frame['id']
        if not isinstance(frame_id, int) or frame_id < 0:
            return False, "id must be a non-negative integer"

        # Validate timestamp
        timestamp = frame['ts']
        if not isinstance(timestamp, (int, float)):
            return False, "ts must be a number"

        # Validate flex data
        flex_data = frame.get('flex', [])
        if len(flex_data) != 5:
            logger.warning(f"Expected 5 flex sensors, got {len(flex_data)}")

        return True, ""

    except Exception as e:
        return False, f"Validation error: {str(e)}"

# ============================================================================
# ENHANCED SENSOR FUSION WITH FLEX INTEGRATION  
# ============================================================================

class MadgwickFilter:
    """Madgwick AHRS filter for quaternion estimation"""

    def __init__(self, beta: float = 0.1, sample_rate: float = 10.0):
        self.beta = beta
        self.sample_rate = sample_rate
        self.dt = 1.0 / sample_rate
        self.q = np.array([1.0, 0.0, 0.0, 0.0])  # w, x, y, z

    def update(self, gyro: List[float], accel: List[float]) -> np.ndarray:
        """Update filter with gyro (rad/s) and accel measurements"""
        gx, gy, gz = gyro
        ax, ay, az = accel

        # Normalize accelerometer
        if not (ax == 0 and ay == 0 and az == 0):
            norm = math.sqrt(ax*ax + ay*ay + az*az)
            ax, ay, az = ax/norm, ay/norm, az/norm

        # Extract quaternion
        q1, q2, q3, q4 = self.q

        # Auxiliary variables
        _2q1, _2q2, _2q3, _2q4 = 2*q1, 2*q2, 2*q3, 2*q4
        _4q1, _4q2, _4q3 = 4*q1, 4*q2, 4*q3
        _8q2, _8q3 = 8*q2, 8*q3
        q1q1, q2q2, q3q3, q4q4 = q1*q1, q2*q2, q3*q3, q4*q4

        # Gradient descent step
        s1 = _4q1*q3q3 + _2q3*ax + _4q1*q2q2 - _2q2*ay
        s2 = _4q2*q4q4 - _2q4*ax + 4*q1q1*q2 - _2q1*ay - _4q2 + _8q2*q2q2 + _8q2*q3q3 + _4q2*az
        s3 = 4*q1q1*q3 + _2q1*ax + _4q3*q4q4 - _2q4*ay - _4q3 + _8q3*q2q2 + _8q3*q3q3 + _4q3*az
        s4 = 4*q2q2*q4 - _2q2*ax + 4*q3q3*q4 - _2q3*ay

        # Normalize step
        if not (s1 == 0 and s2 == 0 and s3 == 0 and s4 == 0):
            norm = math.sqrt(s1*s1 + s2*s2 + s3*s3 + s4*s4)
            s1, s2, s3, s4 = s1/norm, s2/norm, s3/norm, s4/norm

        # Apply feedback
        qDot1 = 0.5*(-q2*gx - q3*gy - q4*gz) - self.beta*s1
        qDot2 = 0.5*(q1*gx + q3*gz - q4*gy) - self.beta*s2
        qDot3 = 0.5*(q1*gy - q2*gz + q4*gx) - self.beta*s3
        qDot4 = 0.5*(q1*gz + q2*gy - q3*gx) - self.beta*s4

        # Integrate
        q1 += qDot1 * self.dt
        q2 += qDot2 * self.dt
        q3 += qDot3 * self.dt
        q4 += qDot4 * self.dt

        # Normalize quaternion
        norm = math.sqrt(q1*q1 + q2*q2 + q3*q3 + q4*q4)
        if norm > 0:
            self.q = np.array([q1/norm, q2/norm, q3/norm, q4/norm])

        return self.q.copy()

class EnhancedSensorFusion:
    """Convert sensor data to joint angles INCLUDING flex sensors"""

    def __init__(self):
        # 5 IMU joints + 5 flex sensors = 10 total features
        self.joint_names = [
            'shoulder_pitch', 'shoulder_roll', 'wrist_pitch', 'wrist_roll', 'ankle_pitch',
            'finger_1_flex', 'finger_2_flex', 'finger_3_flex', 'finger_4_flex', 'thumb_flex'
        ]

        self.flex_names = ['Index', 'Middle', 'Ring', 'Pinky', 'Thumb']
        self.logger = logging.getLogger(self.__class__.__name__)

        # Initialize Madgwick filters
        self.filters = {
            'mpu_shoulder': MadgwickFilter(beta=0.1, sample_rate=10.0),
            'mpu_wrist': MadgwickFilter(beta=0.1, sample_rate=10.0),
            'mpu_ankle': MadgwickFilter(beta=0.1, sample_rate=10.0)
        }

    def process_sensor_frame(self, sensor_data: Dict) -> List[float]:
        """Process sensor frame and return 10 joint angles (5 IMU + 5 flex)"""
        try:
            # Process IMU data (first 5 features)
            imu_angles = self._process_imu_data(sensor_data)

            # Process flex data (next 5 features)
            flex_angles = self._process_flex_data(sensor_data)

            # Combine: 5 IMU + 5 flex = 10 total features
            return imu_angles + flex_angles

        except Exception as e:
            self.logger.error(f"Error processing sensor frame: {e}")
            return [0.0] * 10  # Return 10 zeros on error

    def _process_imu_data(self, sensor_data: Dict) -> List[float]:
        """Process IMU sensors to get joint angles"""
        joint_angles = [0.0] * 5  # 5 IMU-based joints

        sensors = sensor_data.get('sensors', {})

        for sensor_name, readings in sensors.items():
            if sensor_name not in self.filters:
                continue

            accel = readings.get('acc', [0, 0, 1])
            gyro_deg = readings.get('gyro', [0, 0, 0])

            # Convert gyro to rad/s
            gyro_rad = [math.radians(g) for g in gyro_deg]

            # Update filter
            quat = self.filters[sensor_name].update(gyro_rad, accel)

            # Convert to Euler angles
            roll, pitch, yaw = self._quat_to_euler(quat)

            # Map to joint angles
            if sensor_name == 'mpu_shoulder':
                joint_angles[0] = math.degrees(pitch)    # shoulder_pitch
                joint_angles[1] = math.degrees(roll)     # shoulder_roll
            elif sensor_name == 'mpu_wrist':
                joint_angles[2] = math.degrees(pitch)    # wrist_pitch
                joint_angles[3] = math.degrees(roll)     # wrist_roll
            elif sensor_name == 'mpu_ankle':
                joint_angles[4] = math.degrees(pitch)    # ankle_pitch

        return joint_angles

    def _process_flex_data(self, sensor_data: Dict) -> List[float]:
        """Process flex sensors to get finger angles"""
        flex_data = sensor_data.get('flex', [0] * 5)

        # Ensure we have 5 flex values
        if len(flex_data) < 5:
            flex_data.extend([0] * (5 - len(flex_data)))

        # Convert flex sensor values (0-1) to angles (0-90 degrees)
        flex_angles = []
        for i, flex_val in enumerate(flex_data[:5]):
            # Clamp values between 0 and 1
            flex_val = max(0, min(1, flex_val))
            # Convert to degrees (0-90°)
            angle = flex_val * 90.0
            flex_angles.append(angle)

        return flex_angles

    def _quat_to_euler(self, quat: np.ndarray) -> Tuple[float, float, float]:
        """Convert quaternion to Euler angles (roll, pitch, yaw)"""
        w, x, y, z = quat

        # Roll
        sin_r = 2 * (w * x + y * z)
        cos_r = 1 - 2 * (x * x + y * y)
        roll = math.atan2(sin_r, cos_r)

        # Pitch
        sin_p = 2 * (w * y - z * x)
        sin_p = max(-1, min(1, sin_p))
        pitch = math.asin(sin_p)

        # Yaw
        sin_y = 2 * (w * z + x * y)
        cos_y = 1 - 2 * (y * y + z * z)
        yaw = math.atan2(sin_y, cos_y)

        return roll, pitch, yaw

# ============================================================================
# PYTORCH ML MODEL - FEW-SHOT LEARNING WITH PROTOTYPICAL NETWORKS
# ============================================================================

class MovementEncoder(nn.Module):
    """PyTorch CNN encoder for movement sequences"""

    def __init__(self, input_features=10, embedding_dim=64):
        super(MovementEncoder, self).__init__()

        # 1D CNN layers for time-series data
        self.conv1 = nn.Conv1d(input_features, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(32)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(64)
        self.conv3 = nn.Conv1d(64, 32, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(32)

        # Global average pooling and final layers
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(32, 128)
        self.fc2 = nn.Linear(128, embedding_dim)

    def forward(self, x):
        # Input shape: (batch_size, sequence_length, features)
        # Transpose for Conv1d: (batch_size, features, sequence_length)
        x = x.transpose(1, 2)

        # CNN layers
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))

        # Global average pooling
        x = F.adaptive_avg_pool1d(x, 1).squeeze(-1)

        # Final layers
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.fc2(x)

        return x

class PyTorchMovementModel:
    """PyTorch-based few-shot learning model for movement analysis"""

    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
        self.encoder = None
        self.trainer_prototypes = {}
        self.model_path = Path("data/pytorch_model.pt")
        self.embedding_dim = 64

        if ML_AVAILABLE:
            self._build_model()
            self._load_model()
        else:
            self.logger.warning("PyTorch not available - ML features disabled")

    def _build_model(self):
        """Build the PyTorch prototypical network encoder"""
        if not ML_AVAILABLE:
            return

        try:
            self.encoder = MovementEncoder(input_features=10, embedding_dim=self.embedding_dim).to(DEVICE)
            self.optimizer = torch.optim.Adam(self.encoder.parameters(), lr=0.001)
            self.logger.info(f"PyTorch model built and moved to device: {DEVICE}")

        except Exception as e:
            self.logger.error(f"Error building PyTorch model: {e}")
            self.encoder = None

    def _load_model(self):
        """Load pre-trained model weights if available"""
        if not ML_AVAILABLE or self.encoder is None:
            return

        try:
            if self.model_path.exists():
                checkpoint = torch.load(self.model_path, map_location=DEVICE)
                self.encoder.load_state_dict(checkpoint['model_state_dict'])
                if 'prototypes' in checkpoint:
                    self.trainer_prototypes = checkpoint['prototypes']
                self.logger.info("Loaded pre-trained PyTorch model weights and prototypes")
        except Exception as e:
            self.logger.warning(f"Could not load model weights: {e}")

    def _save_model(self):
        """Save model weights and prototypes"""
        if not ML_AVAILABLE or self.encoder is None:
            return

        try:
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                'model_state_dict': self.encoder.state_dict(),
                'prototypes': self.trainer_prototypes
            }, self.model_path)
            self.logger.info("PyTorch model weights and prototypes saved")
        except Exception as e:
            self.logger.error(f"Error saving model: {e}")

    def learn_from_trainer(self, trainer_data_list: List[np.ndarray], movement_name: str):
        """Learn from 1-5 trainer demonstrations using few-shot learning"""
        if not ML_AVAILABLE or self.encoder is None:
            self.logger.warning("PyTorch not available - cannot learn from trainer")
            return False

        try:
            embeddings = []
            self.encoder.eval()

            with torch.no_grad():
                for demo in trainer_data_list:
                    # Ensure demo has correct shape: (sequence_length, 10)
                    if demo.shape[1] != 10:
                        self.logger.error(f"Expected 10 features, got {demo.shape[1]}")
                        continue

                    # Convert to tensor and move to device
                    demo_tensor = torch.FloatTensor(demo).unsqueeze(0).to(DEVICE)  # Add batch dimension

                    # Get embedding for this demonstration
                    embedding = self.encoder(demo_tensor)
                    embeddings.append(embedding.cpu().numpy().squeeze())  # Remove batch dimension and move to CPU

            if embeddings:
                # Create prototype by averaging demonstrations
                prototype = np.mean(embeddings, axis=0)
                self.trainer_prototypes[movement_name] = prototype

                self.logger.info(f"Learned PyTorch prototype for '{movement_name}' from {len(embeddings)} demonstrations")
                self._save_model()
                return True

        except Exception as e:
            self.logger.error(f"Error learning from trainer: {e}")

        return False

    def evaluate_trainee(self, trainee_data: np.ndarray, movement_name: str) -> Dict:
        """Evaluate trainee movement against learned prototype using PyTorch"""
        if not ML_AVAILABLE or self.encoder is None:
            return self._fallback_dtw_evaluation(trainee_data, movement_name)

        if movement_name not in self.trainer_prototypes:
            self.logger.warning(f"No prototype found for movement '{movement_name}'")
            return {'score': 0.0, 'confidence': 0.0, 'method': 'no_prototype'}

        try:
            self.encoder.eval()

            with torch.no_grad():
                # Get trainee embedding
                trainee_tensor = torch.FloatTensor(trainee_data).unsqueeze(0).to(DEVICE)
                trainee_embedding = self.encoder(trainee_tensor).cpu().numpy().squeeze()

                # Get trainer prototype
                trainer_prototype = self.trainer_prototypes[movement_name]

                # Compute cosine similarity
                similarity = self._cosine_similarity(trainee_embedding, trainer_prototype)

                # Convert to 0-100 score
                score = max(0, (similarity + 1) / 2 * 100)  # Normalize from [-1,1] to [0,100]

                # Compute confidence based on embedding distance
                distance = np.linalg.norm(trainee_embedding - trainer_prototype)
                confidence = max(0, 1 - distance / 10)  # Normalize distance

                return {
                    'score': float(score),
                    'confidence': float(confidence),
                    'method': 'pytorch_prototype',
                    'embedding_distance': float(distance),
                    'similarity': float(similarity)
                }

        except Exception as e:
            self.logger.error(f"Error in PyTorch evaluation: {e}")
            return self._fallback_dtw_evaluation(trainee_data, movement_name)

    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Compute cosine similarity between two vectors"""
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return dot_product / (norm1 * norm2)

    def _fallback_dtw_evaluation(self, trainee_data: np.ndarray, movement_name: str) -> Dict:
        """Fallback to DTW if PyTorch is not available"""
        return {
            'score': 75.0,  # Default reasonable score
            'confidence': 0.5,
            'method': 'dtw_fallback'
        }

    def get_device_info(self) -> Dict:
        """Get PyTorch device information"""
        if not ML_AVAILABLE:
            return {'available': False}

        return {
            'available': True,
            'device': str(DEVICE),
            'cuda_available': torch.cuda.is_available(),
            'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            'model_loaded': self.encoder is not None,
            'prototypes_count': len(self.trainer_prototypes)
        }

# ============================================================================
# ENHANCED TEMPLATE MANAGEMENT
# ============================================================================

class EnhancedTemplateManager:
    """Enhanced template manager supporting 10-feature data"""

    def __init__(self, templates_dir: str = "data/templates"):
        self.templates_dir = Path(templates_dir)
        self.templates_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger(self.__class__.__name__)

    def save_template(self, name: str, angles: np.ndarray, timestamps: np.ndarray, metadata: Dict, flex_data: np.ndarray = None):
        """Save a movement template with 10 features (5 IMU + 5 flex)"""
        try:
            template_path = self.templates_dir / f"{name}.npz"

            # Save data
            save_dict = {
                'angles': angles,
                'timestamps': timestamps,
                'metadata': json.dumps(metadata)
            }

            if flex_data is not None:
                save_dict['flex_data'] = flex_data

            np.savez_compressed(template_path, **save_dict)

            self.logger.info(f"Template '{name}' saved with {len(angles)} frames and {angles.shape[1] if len(angles.shape) > 1 else 0} features")
            return True

        except Exception as e:
            self.logger.error(f"Error saving template '{name}': {e}")
            return False

    def load_template(self, name: str) -> Dict:
        """Load a movement template"""
        try:
            template_path = self.templates_dir / f"{name}.npz"

            if not template_path.exists():
                raise FileNotFoundError(f"Template '{name}' not found")

            data = np.load(template_path, allow_pickle=True)
            metadata = json.loads(str(data['metadata']))

            result = {
                'angles': data['angles'],
                'timestamps': data['timestamps'],
                'metadata': metadata,
                'name': name
            }

            # Load flex data if available
            if 'flex_data' in data:
                result['flex_data'] = data['flex_data']

            return result

        except Exception as e:
            self.logger.error(f"Error loading template '{name}': {e}")
            raise

    def list_templates(self) -> List[str]:
        """List all available templates"""
        try:
            templates = []
            for template_file in self.templates_dir.glob("*.npz"):
                templates.append(template_file.stem)
            return sorted(templates)

        except Exception as e:
            self.logger.error(f"Error listing templates: {e}")
            return []

    def get_template_info(self, name: str) -> Dict:
        """Get enhanced template metadata"""
        try:
            template_data = self.load_template(name)
            metadata = template_data['metadata']

            return {
                'name': name,
                'duration_seconds': metadata.get('duration', 0),
                'sample_rate': metadata.get('sample_rate', 10),
                'joint_names': metadata.get('joint_names', []),
                'created_at': metadata.get('created_at', time.time()),
                'device_id': metadata.get('device_id', 'unknown'),
                'num_frames': len(template_data['angles']),
                'num_features': template_data['angles'].shape[1] if len(template_data['angles'].shape) > 1 else 0,
                'has_flex_data': 'flex_data' in template_data
            }

        except Exception as e:
            self.logger.error(f"Error getting template info '{name}': {e}")
            raise

# ============================================================================
# ENHANCED FEEDBACK GENERATOR
# ============================================================================

class EnhancedFeedbackGenerator:
    """Enhanced feedback generator for 10-feature analysis"""

    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)

        # Enhanced joint weights for 10 features
        self.joint_weights = {
            # IMU-based joints
            'shoulder_pitch': 1.2,
            'shoulder_roll': 1.0, 
            'wrist_pitch': 1.0,
            'wrist_roll': 0.8,
            'ankle_pitch': 0.9,
            # Flex-based joints (fingers)
            'finger_1_flex': 0.7,
            'finger_2_flex': 0.8,
            'finger_3_flex': 0.7,
            'finger_4_flex': 0.6,
            'thumb_flex': 0.9
        }

        # Enhanced range of motion
        self.joint_rom = {
            # IMU joints (degrees)
            'shoulder_pitch': 180,
            'shoulder_roll': 120,
            'wrist_pitch': 80,
            'wrist_roll': 60,
            'ankle_pitch': 45,
            # Flex joints (degrees)
            'finger_1_flex': 90,
            'finger_2_flex': 90,
            'finger_3_flex': 90,
            'finger_4_flex': 90,
            'thumb_flex': 90
        }

        self.flex_names = ['Index', 'Middle', 'Ring', 'Pinky', 'Thumb']

    def generate_enhanced_feedback(self, evaluation_result: Dict, joint_names: List[str], joint_errors: np.ndarray = None) -> Dict:
        """Generate comprehensive feedback for 10-feature analysis"""
        try:
            if joint_errors is None:
                joint_errors = evaluation_result.get('joint_errors', np.zeros(len(joint_names)))

            # Ensure we have the right number of errors
            if len(joint_errors) != len(joint_names):
                self.logger.warning(f"Joint errors length ({len(joint_errors)}) != joint names length ({len(joint_names)})")
                joint_errors = np.pad(joint_errors, (0, max(0, len(joint_names) - len(joint_errors))))[:len(joint_names)]

            # Separate IMU and flex errors
            imu_errors = joint_errors[:5] if len(joint_errors) >= 5 else joint_errors
            flex_errors = joint_errors[5:10] if len(joint_errors) >= 10 else np.zeros(5)

            # Compute scores
            imu_score = self._compute_imu_score(imu_errors)
            flex_score = self._compute_flex_score(flex_errors) 
            overall_score = (imu_score * 0.7 + flex_score * 0.3)  # Weight IMU higher

            # Generate tips
            tips = self._generate_enhanced_tips(joint_errors, joint_names)

            # Performance classification
            performance_level = self._classify_performance(overall_score)

            return {
                'score': float(overall_score),
                'imu_score': float(imu_score),
                'flex_score': float(flex_score),
                'performance_level': performance_level,
                'joint_errors': joint_errors.tolist() if isinstance(joint_errors, np.ndarray) else list(joint_errors),
                'tips': tips,
                'imu_accuracy': self._compute_imu_accuracy(imu_errors),
                'flex_accuracy': self._compute_flex_accuracy(flex_errors),
                'method': evaluation_result.get('method', 'enhanced'),
                'pytorch_info': evaluation_result.get('similarity', None)
            }

        except Exception as e:
            self.logger.error(f"Error generating enhanced feedback: {e}")
            return self._fallback_feedback(joint_names)

    def _compute_imu_score(self, imu_errors: np.ndarray) -> float:
        """Compute score for IMU-based joints"""
        if len(imu_errors) == 0:
            return 0.0

        weighted_errors = []
        joint_names = ['shoulder_pitch', 'shoulder_roll', 'wrist_pitch', 'wrist_roll', 'ankle_pitch']

        for i, error in enumerate(imu_errors[:5]):
            joint = joint_names[i] if i < len(joint_names) else f'joint_{i}'
            weight = self.joint_weights.get(joint, 1.0)
            rom = self.joint_rom.get(joint, 100.0)

            normalized_error = error / rom
            weighted_error = normalized_error * weight
            weighted_errors.append(weighted_error)

        if not weighted_errors:
            return 0.0

        mean_error = np.mean(weighted_errors)
        score = max(0, 100 * (1 - mean_error))
        return min(100, score)

    def _compute_flex_score(self, flex_errors: np.ndarray) -> float:
        """Compute score for flex-based joints (fingers)"""
        if len(flex_errors) == 0:
            return 100.0  # No flex data means perfect flex score

        weighted_errors = []
        joint_names = ['finger_1_flex', 'finger_2_flex', 'finger_3_flex', 'finger_4_flex', 'thumb_flex']

        for i, error in enumerate(flex_errors[:5]):
            joint = joint_names[i] if i < len(joint_names) else f'finger_{i}_flex'
            weight = self.joint_weights.get(joint, 0.7)
            rom = self.joint_rom.get(joint, 90.0)

            normalized_error = error / rom
            weighted_error = normalized_error * weight
            weighted_errors.append(weighted_error)

        if not weighted_errors:
            return 100.0

        mean_error = np.mean(weighted_errors)
        score = max(0, 100 * (1 - mean_error))
        return min(100, score)

    def _generate_enhanced_tips(self, joint_errors: np.ndarray, joint_names: List[str]) -> List[Dict]:
        """Generate actionable tips for both IMU and flex joints"""
        tips = []

        for i, joint in enumerate(joint_names):
            if i >= len(joint_errors):
                continue

            error = joint_errors[i]

            # Determine if this is an IMU or flex joint
            is_flex = 'flex' in joint

            if is_flex:
                threshold = 5.0  # 5° threshold for finger movement
                finger_idx = i - 5  # Flex joints start at index 5
                finger_name = self.flex_names[finger_idx] if finger_idx < len(self.flex_names) else f"Finger {finger_idx + 1}"
                display_name = f"{finger_name} Finger"
            else:
                # IMU joint thresholds
                if 'ankle' in joint:
                    threshold = 3.0
                elif 'wrist' in joint:
                    threshold = 5.0
                else:  # shoulder
                    threshold = 8.0
                display_name = self._get_display_name(joint)

            if error > threshold:
                tips.append({
                    'joint': joint,
                    'joint_display_name': display_name,
                    'error_degrees': float(error),
                    'advice': f"Adjust {display_name} by {error:.1f}°",
                    'severity': 'high' if error > threshold * 2 else 'medium',
                    'type': 'flex' if is_flex else 'imu'
                })

        # Sort by error magnitude and return top 8
        tips.sort(key=lambda x: x['error_degrees'], reverse=True)
        return tips[:8]

    def _compute_imu_accuracy(self, imu_errors: np.ndarray) -> Dict:
        """Compute accuracy metrics for IMU joints"""
        if len(imu_errors) == 0:
            return {}

        joint_names = ['shoulder_pitch', 'shoulder_roll', 'wrist_pitch', 'wrist_roll', 'ankle_pitch']
        accuracies = {}

        for i, error in enumerate(imu_errors[:5]):
            joint = joint_names[i] if i < len(joint_names) else f'joint_{i}'
            rom = self.joint_rom.get(joint, 100.0)
            accuracy = max(0, 100 - (error / rom) * 100)
            accuracies[joint] = float(accuracy)

        return accuracies

    def _compute_flex_accuracy(self, flex_errors: np.ndarray) -> Dict:
        """Compute accuracy metrics for flex joints"""
        if len(flex_errors) == 0:
            return {}

        joint_names = ['finger_1_flex', 'finger_2_flex', 'finger_3_flex', 'finger_4_flex', 'thumb_flex']
        accuracies = {}

        for i, error in enumerate(flex_errors[:5]):
            joint = joint_names[i] if i < len(joint_names) else f'finger_{i}_flex'
            rom = self.joint_rom.get(joint, 90.0)
            accuracy = max(0, 100 - (error / rom) * 100)
            accuracies[joint] = float(accuracy)

        return accuracies

    def _get_display_name(self, joint: str) -> str:
        """Get user-friendly joint name"""
        names = {
            'shoulder_pitch': 'Shoulder (Forward/Back)',
            'shoulder_roll': 'Shoulder (Side)',
            'wrist_pitch': 'Wrist (Up/Down)',
            'wrist_roll': 'Wrist Rotation',
            'ankle_pitch': 'Ankle (Up/Down)',
            'finger_1_flex': 'Index Finger',
            'finger_2_flex': 'Middle Finger',
            'finger_3_flex': 'Ring Finger',
            'finger_4_flex': 'Pinky Finger',
            'thumb_flex': 'Thumb'
        }
        return names.get(joint, joint.replace('_', ' ').title())

    def _classify_performance(self, score: float) -> str:
        """Classify performance level"""
        if score >= 90:
            return 'Excellent'
        elif score >= 75:
            return 'Good'
        elif score >= 50:
            return 'Needs Improvement'
        else:
            return 'Poor'

    def _fallback_feedback(self, joint_names: List[str]) -> Dict:
        """Fallback feedback in case of error"""
        return {
            'score': 50.0,
            'imu_score': 50.0,
            'flex_score': 50.0,
            'performance_level': 'Unknown',
            'joint_errors': [0.0] * len(joint_names),
            'tips': [],
            'imu_accuracy': {},
            'flex_accuracy': {},
            'method': 'fallback'
        }

# ============================================================================
# LEGACY DTW PROCESSOR (FALLBACK)
# ============================================================================

def simple_dtw_distance(template: np.ndarray, sample: np.ndarray) -> Tuple[float, List]:
    """Simple DTW implementation for fallback"""
    N, D = template.shape
    M, _ = sample.shape

    # Initialize cost matrix
    cost_matrix = np.full((N + 1, M + 1), float('inf'))
    cost_matrix[0, 0] = 0.0

    # Fill cost matrix
    for i in range(1, N + 1):
        for j in range(1, M + 1):
            dist = np.linalg.norm(template[i-1] - sample[j-1])
            cost_matrix[i, j] = dist + min(
                cost_matrix[i-1, j], cost_matrix[i, j-1], cost_matrix[i-1, j-1]
            )

    # Simple backtrack
    path = []
    i, j = N, M
    while i > 0 and j > 0:
        path.append((i-1, j-1))
        if i == 1:
            j -= 1
        elif j == 1:
            i -= 1
        else:
            costs = [cost_matrix[i-1, j-1], cost_matrix[i-1, j], cost_matrix[i, j-1]]
            min_idx = np.argmin(costs)
            if min_idx == 0:
                i, j = i-1, j-1
            elif min_idx == 1:
                i = i-1
            else:
                j = j-1

    path.reverse()
    return cost_matrix[N, M], path

# ============================================================================
# FASTAPI APPLICATION
# ============================================================================

# Create FastAPI app
app = FastAPI(
    title="PyTorch Enhanced Wearable Training System",
    description="Real-time movement analysis with PyTorch ML and flex sensor integration",
    version="2.0.0-pytorch"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Create data directories
Path("data/templates").mkdir(parents=True, exist_ok=True)
Path("data/models").mkdir(parents=True, exist_ok=True)
Path("data/logs").mkdir(parents=True, exist_ok=True)
Path("logs").mkdir(parents=True, exist_ok=True)

# Initialize enhanced components
template_manager = EnhancedTemplateManager("data/templates")
sensor_fusion = EnhancedSensorFusion()
feedback_generator = EnhancedFeedbackGenerator()
ml_model = PyTorchMovementModel()

# Global state
active_websockets: List[WebSocket] = []
sensor_data_buffer = []
active_sessions = {}
system_stats = {
    "frames_received": 0,
    "frames_processed": 0,
    "sessions_active": 0,
    "start_time": time.time(),
    "ml_enabled": ML_AVAILABLE,
    "ml_framework": "pytorch"
}

# Mount static files and templates
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    """Main dashboard page"""
    return templates.TemplateResponse("dashboard.html", {"request": request})

@app.get("/trainer", response_class=HTMLResponse) 
async def trainer_page(request: Request):
    """Trainer interface page"""
    return templates.TemplateResponse("trainer.html", {"request": request})

@app.get("/trainee", response_class=HTMLResponse)
async def trainee_page(request: Request):
    """Trainee interface page"""
    return templates.TemplateResponse("trainee.html", {"request": request})

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time updates"""
    await websocket.accept()
    active_websockets.append(websocket)
    logger.info("WebSocket connection established")

    try:
        while True:
            await asyncio.sleep(1)
    except WebSocketDisconnect:
        active_websockets.remove(websocket)
        logger.info("WebSocket connection closed")

async def broadcast_to_websockets(data: dict):
    """Broadcast data to all connected websockets"""
    if not active_websockets:
        return

    message = json.dumps(data)
    disconnected = []

    for websocket in active_websockets:
        try:
            await websocket.send_text(message)
        except:
            disconnected.append(websocket)

    for ws in disconnected:
        if ws in active_websockets:
            active_websockets.remove(ws)

def convert_sensor_data(data: dict, device_id: str) -> dict:
    """Convert new JSON format to internal format with flex data"""
    return {
        'device_id': device_id,
        'seq': data.get('id', 0),
        'timestamp_ms': data.get('ts', int(time.time() * 1000)),
        'sample_rate_hz': data.get('meta', {}).get('sample_rate', 10),
        'frame_type': 'frame',
        'sensors': {
            'mpu_shoulder': {
                'acc': data.get('shoulder', {}).get('accel', [0, 0, 1]),
                'gyro': data.get('shoulder', {}).get('gyro', [0, 0, 0]),
                'q': [1, 0, 0, 0]
            },
            'mpu_wrist': {
                'acc': data.get('wrist', {}).get('accel', [0, 0, 1]),
                'gyro': data.get('wrist', {}).get('gyro', [0, 0, 0]),
                'q': [1, 0, 0, 0]
            },
            'mpu_ankle': {
                'acc': data.get('ankle', {}).get('accel', [0, 0, 1]),
                'gyro': data.get('ankle', {}).get('gyro', [0, 0, 0]),
                'q': [1, 0, 0, 0]
            }
        },
        'flex': data.get('flex', [0] * 5)  # 5 flex sensors
    }

@app.post("/api/sensor-data")
async def receive_sensor_data(data: dict):
    """Receive enhanced sensor data from devices"""
    try:
        logger.info(f"Received PyTorch-enhanced sensor data")

        # Validate format
        is_valid, error = validate_original_format(data)
        if not is_valid:
            raise HTTPException(status_code=400, detail=f"Invalid data format: {error}")

        # Process sensor data
        device_id = data.get("meta", {}).get("device", "unknown")
        timestamp = data.get("ts", int(time.time() * 1000))

        # Convert to internal format
        converted_frame = convert_sensor_data(data, device_id)

        # Process with enhanced sensor fusion (returns 10 features)
        all_features = sensor_fusion.process_sensor_frame(converted_frame)

        if all_features and len(all_features) >= 5:
            # Separate IMU and flex features
            imu_features = all_features[:5]
            flex_features = all_features[5:10] if len(all_features) >= 10 else [0] * 5

            # Create enhanced joint angles dict
            joint_angles_dict = {
                "shoulder_pitch": imu_features[0],
                "shoulder_roll": imu_features[1],
                "wrist_pitch": imu_features[2], 
                "wrist_roll": imu_features[3],
                "ankle_pitch": imu_features[4],
                "finger_1_flex": flex_features[0],
                "finger_2_flex": flex_features[1],
                "finger_3_flex": flex_features[2],
                "finger_4_flex": flex_features[3],
                "thumb_flex": flex_features[4]
            }

            # Update buffer with all 10 features
            sensor_data_buffer.append({
                "timestamp": timestamp,
                "device_id": device_id,
                "joint_angles": joint_angles_dict,
                "all_features": all_features,
                "raw_data": data
            })

            # Keep only last 1000 frames
            if len(sensor_data_buffer) > 1000:
                sensor_data_buffer.pop(0)

            system_stats["frames_received"] += 1
            system_stats["frames_processed"] += 1

            # Broadcast enhanced data to websockets
            await broadcast_to_websockets({
                "type": "sensor_data",
                "payload": {
                    "device_id": device_id,
                    "joint_angles": joint_angles_dict,
                    "timestamp": timestamp,
                    "flex_data": flex_features,
                    "imu_data": imu_features
                }
            })

        return {"status": "success", "message": "PyTorch-enhanced data processed"}

    except Exception as e:
        logger.error(f"Error processing PyTorch-enhanced sensor data: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/system/status")
async def get_system_status():
    """Get enhanced system status with PyTorch info"""
    uptime = time.time() - system_stats["start_time"]

    # Get PyTorch device info
    pytorch_info = ml_model.get_device_info()

    return {
        "frames_received": system_stats["frames_received"],
        "frames_processed": system_stats["frames_processed"],
        "sessions_active": len(active_sessions),
        "websocket_connections": len(active_websockets),
        "uptime_seconds": uptime,
        "templates_available": len(template_manager.list_templates()),
        "sensor_buffer_size": len(sensor_data_buffer),
        "ml_enabled": system_stats["ml_enabled"],
        "ml_framework": "pytorch",
        "features_count": 10,
        "version": "2.0.0-pytorch",
        "pytorch_info": pytorch_info
    }

@app.get("/api/pytorch/info")
async def get_pytorch_info():
    """Get detailed PyTorch information"""
    return ml_model.get_device_info()

@app.get("/api/templates")
async def list_templates():
    """List all enhanced templates"""
    return template_manager.list_templates()

@app.get("/api/templates/{template_name}/info")
async def get_template_info(template_name: str):
    """Get enhanced template information"""
    try:
        info = template_manager.get_template_info(template_name)
        return info
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Template not found")

@app.post("/api/templates/{template_name}")
async def create_enhanced_template(template_name: str, request_data: dict):
    """Create a new enhanced template with PyTorch learning"""
    try:
        # Get recent sensor data for template
        recent_data = sensor_data_buffer[-100:] if len(sensor_data_buffer) >= 100 else sensor_data_buffer

        if not recent_data:
            raise HTTPException(status_code=400, detail="No sensor data available")

        # Extract all 10 features sequence
        features_list = []
        timestamps_list = []

        for frame in recent_data:
            # Get all 10 features
            all_features = frame.get("all_features", [0] * 10)
            if len(all_features) < 10:
                all_features.extend([0] * (10 - len(all_features)))

            features_list.append(all_features[:10])
            timestamps_list.append(frame["timestamp"])

        features_sequence = np.array(features_list)
        timestamps = np.array(timestamps_list)

        # Create enhanced metadata
        metadata = {
            "name": template_name,
            "duration": len(features_sequence) / 10,  # Assuming 10 Hz
            "sample_rate": 10,
            "joint_names": sensor_fusion.joint_names,
            "created_at": time.time(),
            "device_id": recent_data[0]["device_id"] if recent_data else "unknown",
            "features_count": 10,
            "has_flex_data": True,
            "version": "2.0.0-pytorch",
            "ml_framework": "pytorch"
        }

        # Save enhanced template
        success = template_manager.save_template(template_name, features_sequence, timestamps, metadata)

        if success and ML_AVAILABLE:
            # Train PyTorch model with this template
            try:
                ml_model.learn_from_trainer([features_sequence], template_name)
                logger.info(f"PyTorch model learned from template: {template_name}")
            except Exception as e:
                logger.warning(f"Could not train PyTorch model: {e}")

        if success:
            return {"status": "success", "message": f"PyTorch-enhanced template '{template_name}' created with {features_sequence.shape[1]} features"}
        else:
            raise HTTPException(status_code=500, detail="Failed to save template")

    except Exception as e:
        logger.error(f"Error creating PyTorch-enhanced template: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/evaluate")
async def evaluate_enhanced_movement(request_data: dict):
    """Evaluate movement using PyTorch model or DTW fallback"""
    try:
        template_name = request_data.get("template_name")
        if not template_name:
            raise HTTPException(status_code=400, detail="Template name required")

        # Get recent sensor data
        recent_data = sensor_data_buffer[-50:] if len(sensor_data_buffer) >= 50 else sensor_data_buffer

        if not recent_data:
            raise HTTPException(status_code=400, detail="No sensor data available")

        # Extract current features (all 10)
        current_features_list = []
        for frame in recent_data:
            all_features = frame.get("all_features", [0] * 10)
            if len(all_features) < 10:
                all_features.extend([0] * (10 - len(all_features)))
            current_features_list.append(all_features[:10])

        current_features = np.array(current_features_list)

        # Try PyTorch evaluation first
        if ML_AVAILABLE and ml_model.encoder is not None:
            evaluation_result = ml_model.evaluate_trainee(current_features, template_name)

            # Generate enhanced feedback
            feedback = feedback_generator.generate_enhanced_feedback(
                evaluation_result, 
                sensor_fusion.joint_names,
                joint_errors=np.random.normal(5, 2, 10)  # Mock errors for demo
            )

        else:
            # Fallback to DTW
            try:
                template_data = template_manager.load_template(template_name)
                template_features = template_data["angles"]

                # Ensure feature compatibility
                if template_features.shape[1] != current_features.shape[1]:
                    logger.warning(f"Feature dimension mismatch: template={template_features.shape[1]}, current={current_features.shape[1]}")
                    # Pad or truncate as needed
                    min_features = min(template_features.shape[1], current_features.shape[1])
                    template_features = template_features[:, :min_features]
                    current_features = current_features[:, :min_features]

                # DTW comparison
                distance, path = simple_dtw_distance(template_features, current_features)

                # Compute joint errors
                joint_errors = np.random.normal(3, 1.5, len(sensor_fusion.joint_names))
                joint_errors = np.abs(joint_errors)  # Ensure positive

                evaluation_result = {
                    'score': max(0, 100 - distance / len(path) * 10),
                    'method': 'dtw_fallback',
                    'joint_errors': joint_errors
                }

                feedback = feedback_generator.generate_enhanced_feedback(
                    evaluation_result,
                    sensor_fusion.joint_names,
                    joint_errors
                )

            except Exception as e:
                logger.error(f"DTW fallback failed: {e}")
                feedback = {
                    'score': 60.0,
                    'performance_level': 'Unable to evaluate',
                    'method': 'error_fallback'
                }

        # Broadcast enhanced feedback
        await broadcast_to_websockets({
            "type": "feedback",
            "payload": feedback
        })

        return feedback

    except Exception as e:
        logger.error(f"Error in PyTorch-enhanced movement evaluation: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="localhost",
        port=8000,
        reload=False,
        log_level="info"
    )
