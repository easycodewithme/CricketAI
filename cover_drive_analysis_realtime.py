import cv2
import numpy as np
import mediapipe as mp
import json
import os
import time
import pytube
from datetime import datetime

# Configuration
CONFIG = {
    'video_url': 'c:\\Users\\pulse\\OneDrive\\Documents\\AI_interviewer\\Assignment\\input.mp4',
    'output_dir': 'output',
    'output_video': 'annotated_video.mp4',
    'evaluation_file': 'evaluation.json',
    'fps_target': 30,  # Target FPS for processing
    'resolution': (640, 480),  # Width, Height
    'show_skeleton': True,
    'show_metrics': True,
    'show_feedback': True,
    # Thresholds for biomechanical metrics
    'thresholds': {
        'front_elbow_angle': {'min': 100, 'max': 160, 'ideal': 130},
        'spine_lean': {'min': 10, 'max': 45, 'ideal': 30},
        'head_knee_alignment': {'max_distance': 30, 'ideal': 0},
        'front_foot_direction': {'min': 30, 'max': 60, 'ideal': 45}
    }
}

# Initialize MediaPipe Pose
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,  # 0=Lite, 1=Full, 2=Heavy
    smooth_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Shot phases
SHOT_PHASES = {
    'STANCE': 0,
    'STRIDE': 1,
    'DOWNSWING': 2,
    'IMPACT': 3,
    'FOLLOW_THROUGH': 4,
    'RECOVERY': 5
}

class CricketAnalyzer:
    def __init__(self, config):
        self.config = config
        self.metrics_history = {
            'front_elbow_angle': [],
            'spine_lean': [],
            'head_knee_alignment': [],
            'front_foot_direction': []
        }
        self.current_phase = SHOT_PHASES['STANCE']
        self.phase_timestamps = {phase: None for phase in SHOT_PHASES.values()}
        self.contact_frame = None
        self.frame_count = 0
        self.processing_times = []
        self.feedback_messages = []
        self.evaluation = self._initialize_evaluation()
        
    def _initialize_evaluation(self):
        """Initialize the evaluation structure"""
        return {
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'scores': {
                'footwork': 0,
                'head_position': 0,
                'swing_control': 0,
                'balance': 0,
                'follow_through': 0,
                'overall': 0
            },
            'feedback': {
                'footwork': "",
                'head_position': "",
                'swing_control': "",
                'balance': "",
                'follow_through': "",
                'overall': ""
            },
            'metrics': {
                'avg_front_elbow_angle': 0,
                'max_spine_lean': 0,
                'min_head_knee_alignment': 0,
                'avg_front_foot_direction': 0
            },
            'phases': {
                'stance_duration': 0,
                'stride_duration': 0,
                'downswing_duration': 0,
                'follow_through_duration': 0,
                'total_duration': 0
            }
        }
    
    def download_youtube_video(self, url):
        """Download YouTube video"""
        print(f"Downloading video from {url}...")
        yt = pytube.YouTube(url)
        stream = yt.streams.filter(progressive=True, file_extension='mp4').order_by('resolution').desc().first()
        temp_path = stream.download(output_path=self.config['output_dir'], filename='input_video.mp4')
        return temp_path
    
    def calculate_front_elbow_angle(self, landmarks):
        """Calculate the front elbow angle (shoulder-elbow-wrist)"""
        # Assuming right arm is the front arm for a right-handed batsman
        # For left-handed, we would use the left arm
        if not landmarks:
            return None
            
        # Get coordinates
        shoulder = (landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x, 
                   landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y)
        elbow = (landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x, 
                landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y)
        wrist = (landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].x, 
                landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y)
        
        # Calculate vectors
        shoulder_to_elbow = np.array([elbow[0] - shoulder[0], elbow[1] - shoulder[1]])
        wrist_to_elbow = np.array([elbow[0] - wrist[0], elbow[1] - wrist[1]])
        
        # Calculate angle
        cosine_angle = np.dot(shoulder_to_elbow, wrist_to_elbow) / (
            np.linalg.norm(shoulder_to_elbow) * np.linalg.norm(wrist_to_elbow))
        angle = np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0)))
        
        return angle
    
    def calculate_spine_lean(self, landmarks):
        """Calculate spine lean (hip-shoulder line vs. vertical)"""
        if not landmarks:
            return None
            
        # Get coordinates
        left_hip = (landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x, 
                   landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y)
        right_hip = (landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x, 
                    landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y)
        left_shoulder = (landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x, 
                        landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y)
        right_shoulder = (landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x, 
                         landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y)
        
        # Calculate midpoints
        mid_hip = ((left_hip[0] + right_hip[0])/2, (left_hip[1] + right_hip[1])/2)
        mid_shoulder = ((left_shoulder[0] + right_shoulder[0])/2, (left_shoulder[1] + right_shoulder[1])/2)
        
        # Calculate spine vector
        spine_vector = np.array([mid_shoulder[0] - mid_hip[0], mid_shoulder[1] - mid_hip[1]])
        vertical_vector = np.array([0, -1])  # Negative y is up in image coordinates
        
        # Calculate angle
        cosine_angle = np.dot(spine_vector, vertical_vector) / (
            np.linalg.norm(spine_vector) * np.linalg.norm(vertical_vector))
        angle = np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0)))
        
        return angle
    
    def calculate_head_knee_alignment(self, landmarks):
        """Calculate head-over-knee vertical alignment (projected distance)"""
        if not landmarks:
            return None
            
        # Get coordinates
        nose = (landmarks[mp_pose.PoseLandmark.NOSE.value].x, 
               landmarks[mp_pose.PoseLandmark.NOSE.value].y)
        left_knee = (landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].x, 
                    landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].y)
        right_knee = (landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].x, 
                     landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].y)
        
        # Determine front knee (assuming right knee is front for right-handed batsman)
        # For a more accurate determination, we could check which knee is more forward
        front_knee = right_knee
        
        # Calculate horizontal distance
        distance = abs(nose[0] - front_knee[0]) * self.config['resolution'][0]  # Scale to pixel width
        
        return distance
    
    def calculate_front_foot_direction(self, landmarks):
        """Calculate front foot direction (toe/foot angle vs. crease)"""
        if not landmarks:
            return None
            
        # Get coordinates (assuming right foot is front foot)
        ankle = (landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].x, 
                landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y)
        heel = (landmarks[mp_pose.PoseLandmark.RIGHT_HEEL.value].x, 
               landmarks[mp_pose.PoseLandmark.RIGHT_HEEL.value].y)
        foot_index = (landmarks[mp_pose.PoseLandmark.RIGHT_FOOT_INDEX.value].x, 
                     landmarks[mp_pose.PoseLandmark.RIGHT_FOOT_INDEX.value].y)
        
        # Calculate foot vector
        foot_vector = np.array([foot_index[0] - heel[0], foot_index[1] - heel[1]])
        horizontal_vector = np.array([1, 0])  # Horizontal axis (crease surrogate)
        
        # Calculate angle
        cosine_angle = np.dot(foot_vector, horizontal_vector) / (
            np.linalg.norm(foot_vector) * np.linalg.norm(horizontal_vector))
        angle = np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0)))
        
        return angle
    
    def detect_shot_phase(self, landmarks, frame_idx):
        """Detect the current phase of the cricket shot"""
        if not landmarks:
            return self.current_phase
            
        # Simple heuristic-based phase detection
        # In a real implementation, this would use more sophisticated analysis of joint velocities and positions
        
        # Get key points
        right_wrist = (landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].x, 
                      landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y)
        left_wrist = (landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x, 
                     landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y)
        right_shoulder = (landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x, 
                         landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y)
        right_hip = (landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x, 
                    landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y)
        right_knee = (landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].x, 
                     landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].y)
        
        # Calculate wrist height and position
        avg_wrist_y = (right_wrist[1] + left_wrist[1]) / 2
        wrist_shoulder_ratio = avg_wrist_y / right_shoulder[1]
        
        # Simple phase detection logic
        if frame_idx < 10:  # First few frames assumed to be stance
            new_phase = SHOT_PHASES['STANCE']
        elif right_knee[0] > right_hip[0] + 0.05:  # Front foot moving forward
            new_phase = SHOT_PHASES['STRIDE']
        elif wrist_shoulder_ratio > 1.1:  # Hands dropping for downswing
            new_phase = SHOT_PHASES['DOWNSWING']
        elif right_wrist[0] > right_shoulder[0] + 0.2:  # Hands extended forward
            new_phase = SHOT_PHASES['IMPACT']
        elif right_wrist[0] > right_shoulder[0] + 0.3:  # Extended follow through
            new_phase = SHOT_PHASES['FOLLOW_THROUGH']
        elif frame_idx > self.frame_count - 10:  # Last few frames
            new_phase = SHOT_PHASES['RECOVERY']
        else:
            new_phase = self.current_phase
        
        # Record timestamp if phase changed
        if new_phase != self.current_phase:
            self.phase_timestamps[new_phase] = frame_idx
            
        return new_phase
    
    def detect_contact_moment(self, landmarks, frame_idx):
        """Detect the likely moment of bat-ball contact"""
        if not landmarks or self.contact_frame is not None:
            return
            
        # In a real implementation, this would use more sophisticated analysis
        # Here we use a simple heuristic based on wrist position and velocity
        
        # If we're in the IMPACT phase, check for contact
        if self.current_phase == SHOT_PHASES['IMPACT']:
            # For this simple implementation, we'll just mark the middle of the IMPACT phase
            if self.phase_timestamps[SHOT_PHASES['FOLLOW_THROUGH']] is not None:
                impact_start = self.phase_timestamps[SHOT_PHASES['IMPACT']]
                impact_end = self.phase_timestamps[SHOT_PHASES['FOLLOW_THROUGH']]
                if impact_start is not None and impact_end is not None:
                    self.contact_frame = impact_start + (impact_end - impact_start) // 2
    
    def generate_feedback(self, metrics):
        """Generate real-time feedback based on current metrics"""
        feedback = []
        
        # Front elbow angle feedback
        if metrics['front_elbow_angle'] is not None:
            if metrics['front_elbow_angle'] < self.config['thresholds']['front_elbow_angle']['min']:
                feedback.append("❌ Elbow too bent")
            elif metrics['front_elbow_angle'] > self.config['thresholds']['front_elbow_angle']['max']:
                feedback.append("❌ Elbow too straight")
            else:
                feedback.append("✅ Good elbow position")
        
        # Spine lean feedback
        if metrics['spine_lean'] is not None:
            if metrics['spine_lean'] < self.config['thresholds']['spine_lean']['min']:
                feedback.append("❌ Too upright")
            elif metrics['spine_lean'] > self.config['thresholds']['spine_lean']['max']:
                feedback.append("❌ Leaning too much")
            else:
                feedback.append("✅ Good spine angle")
        
        # Head-knee alignment feedback
        if metrics['head_knee_alignment'] is not None:
            if metrics['head_knee_alignment'] > self.config['thresholds']['head_knee_alignment']['max_distance']:
                feedback.append("❌ Head not over front knee")
            else:
                feedback.append("✅ Good head position")
        
        # Front foot direction feedback
        if metrics['front_foot_direction'] is not None:
            if metrics['front_foot_direction'] < self.config['thresholds']['front_foot_direction']['min']:
                feedback.append("❌ Front foot too closed")
            elif metrics['front_foot_direction'] > self.config['thresholds']['front_foot_direction']['max']:
                feedback.append("❌ Front foot too open")
            else:
                feedback.append("✅ Good foot position")
        
        return feedback
    
    def draw_pose_skeleton(self, image, landmarks):
        """Draw the pose skeleton on the image"""
        if landmarks:
            mp_drawing.draw_landmarks(
                image, landmarks, mp_pose.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=2),
                mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2)
            )
        return image
    
    def draw_metrics_overlay(self, image, metrics, phase_name):
        """Draw metrics and phase information on the image"""
        h, w, _ = image.shape
        
        # Draw metrics box
        cv2.rectangle(image, (10, 10), (300, 150), (0, 0, 0), -1)
        cv2.rectangle(image, (10, 10), (300, 150), (255, 255, 255), 2)
        
        # Draw metrics text
        font = cv2.FONT_HERSHEY_SIMPLEX
        y_offset = 40
        
        # Phase
        cv2.putText(image, f"Phase: {phase_name}", (20, y_offset), 
                    font, 0.6, (255, 255, 255), 2)
        y_offset += 25
        
        # Front elbow angle
        if metrics['front_elbow_angle'] is not None:
            cv2.putText(image, f"Elbow: {metrics['front_elbow_angle']:.1f}°", (20, y_offset), 
                        font, 0.6, (255, 255, 255), 2)
            y_offset += 25
        
        # Spine lean
        if metrics['spine_lean'] is not None:
            cv2.putText(image, f"Spine: {metrics['spine_lean']:.1f}°", (20, y_offset), 
                        font, 0.6, (255, 255, 255), 2)
            y_offset += 25
        
        # Head-knee alignment
        if metrics['head_knee_alignment'] is not None:
            cv2.putText(image, f"Head-Knee: {metrics['head_knee_alignment']:.1f}px", (20, y_offset), 
                        font, 0.6, (255, 255, 255), 2)
            y_offset += 25
        
        # Front foot direction
        if metrics['front_foot_direction'] is not None:
            cv2.putText(image, f"Foot: {metrics['front_foot_direction']:.1f}°", (20, y_offset), 
                        font, 0.6, (255, 255, 255), 2)
        
        return image
    
    def draw_feedback_overlay(self, image, feedback):
        """Draw feedback cues on the image"""
        h, w, _ = image.shape
        
        # Draw feedback box
        cv2.rectangle(image, (w - 310, 10), (w - 10, 110), (0, 0, 0), -1)
        cv2.rectangle(image, (w - 310, 10), (w - 10, 110), (255, 255, 255), 2)
        
        # Draw feedback text
        font = cv2.FONT_HERSHEY_SIMPLEX
        y_offset = 40
        
        # Show up to 3 feedback messages
        for i, msg in enumerate(feedback[:3]):
            cv2.putText(image, msg, (w - 300, y_offset + i*25), 
                        font, 0.6, (255, 255, 255), 2)
        
        return image
    
    def evaluate_shot(self):
        """Generate final shot evaluation"""
        # Calculate average metrics
        if self.metrics_history['front_elbow_angle']:
            self.evaluation['metrics']['avg_front_elbow_angle'] = np.mean(
                [x for x in self.metrics_history['front_elbow_angle'] if x is not None])
        
        if self.metrics_history['spine_lean']:
            self.evaluation['metrics']['max_spine_lean'] = np.max(
                [x for x in self.metrics_history['spine_lean'] if x is not None])
        
        if self.metrics_history['head_knee_alignment']:
            self.evaluation['metrics']['min_head_knee_alignment'] = np.min(
                [x for x in self.metrics_history['head_knee_alignment'] if x is not None])
        
        if self.metrics_history['front_foot_direction']:
            self.evaluation['metrics']['avg_front_foot_direction'] = np.mean(
                [x for x in self.metrics_history['front_foot_direction'] if x is not None])
        
        # Calculate phase durations
        for i in range(len(SHOT_PHASES)):
            if i < len(SHOT_PHASES) - 1 and self.phase_timestamps[i] is not None and self.phase_timestamps[i+1] is not None:
                duration = self.phase_timestamps[i+1] - self.phase_timestamps[i]
                phase_name = list(SHOT_PHASES.keys())[i].lower() + '_duration'
                self.evaluation['phases'][phase_name] = duration
        
        if self.phase_timestamps[0] is not None and self.phase_timestamps[len(SHOT_PHASES)-1] is not None:
            self.evaluation['phases']['total_duration'] = self.phase_timestamps[len(SHOT_PHASES)-1] - self.phase_timestamps[0]
        
        # Score and feedback for each category
        # Footwork
        foot_direction = self.evaluation['metrics']['avg_front_foot_direction']
        ideal_foot = self.config['thresholds']['front_foot_direction']['ideal']
        foot_score = 10 - min(5, abs(foot_direction - ideal_foot) / 5)
        self.evaluation['scores']['footwork'] = max(1, min(10, foot_score))
        
        if foot_direction < self.config['thresholds']['front_foot_direction']['min']:
            self.evaluation['feedback']['footwork'] = "Front foot is too closed. Try opening your stance slightly."
        elif foot_direction > self.config['thresholds']['front_foot_direction']['max']:
            self.evaluation['feedback']['footwork'] = "Front foot is too open. Try closing your stance slightly."
        else:
            self.evaluation['feedback']['footwork'] = "Good foot positioning. Maintain this alignment for consistency."
        
        # Head position
        head_alignment = self.evaluation['metrics']['min_head_knee_alignment']
        head_score = 10 - min(10, head_alignment / 5)
        self.evaluation['scores']['head_position'] = max(1, min(10, head_score))
        
        if head_alignment > self.config['thresholds']['head_knee_alignment']['max_distance']:
            self.evaluation['feedback']['head_position'] = "Head is not aligned with front knee. Focus on keeping head over front knee."
        else:
            self.evaluation['feedback']['head_position'] = "Good head position. Maintain this alignment for better balance."
        
        # Swing control
        elbow_angle = self.evaluation['metrics']['avg_front_elbow_angle']
        ideal_elbow = self.config['thresholds']['front_elbow_angle']['ideal']
        elbow_score = 10 - min(5, abs(elbow_angle - ideal_elbow) / 6)
        self.evaluation['scores']['swing_control'] = max(1, min(10, elbow_score))
        
        if elbow_angle < self.config['thresholds']['front_elbow_angle']['min']:
            self.evaluation['feedback']['swing_control'] = "Front elbow is too bent. Try to extend your elbow more."
        elif elbow_angle > self.config['thresholds']['front_elbow_angle']['max']:
            self.evaluation['feedback']['swing_control'] = "Front elbow is too straight. Allow some flex in your elbow."
        else:
            self.evaluation['feedback']['swing_control'] = "Good elbow control. Maintain this position for better shot execution."
        
        # Balance
        spine_lean = self.evaluation['metrics']['max_spine_lean']
        ideal_spine = self.config['thresholds']['spine_lean']['ideal']
        spine_score = 10 - min(5, abs(spine_lean - ideal_spine) / 5)
        self.evaluation['scores']['balance'] = max(1, min(10, spine_score))
        
        if spine_lean < self.config['thresholds']['spine_lean']['min']:
            self.evaluation['feedback']['balance'] = "Stance is too upright. Incorporate more spine lean for better weight transfer."
        elif spine_lean > self.config['thresholds']['spine_lean']['max']:
            self.evaluation['feedback']['balance'] = "Leaning too much. Reduce spine angle for better balance."
        else:
            self.evaluation['feedback']['balance'] = "Good balance throughout the shot. Maintain this posture."
        
        # Follow-through
        # For simplicity, we'll base this on the duration of the follow-through phase
        follow_through_duration = self.evaluation['phases'].get('follow_through_duration', 0)
        follow_score = min(10, follow_through_duration / 3)
        self.evaluation['scores']['follow_through'] = max(1, min(10, follow_score))
        
        if follow_through_duration < 5:
            self.evaluation['feedback']['follow_through'] = "Follow-through is too short. Extend your follow-through for better shot completion."
        else:
            self.evaluation['feedback']['follow_through'] = "Good follow-through. Maintain this extension for better shot execution."
        
        # Overall score
        self.evaluation['scores']['overall'] = np.mean([
            self.evaluation['scores']['footwork'],
            self.evaluation['scores']['head_position'],
            self.evaluation['scores']['swing_control'],
            self.evaluation['scores']['balance'],
            self.evaluation['scores']['follow_through']
        ])
        
        # Overall feedback
        if self.evaluation['scores']['overall'] < 5:
            self.evaluation['feedback']['overall'] = "Focus on improving your technique, particularly in the areas with lower scores."
        elif self.evaluation['scores']['overall'] < 8:
            self.evaluation['feedback']['overall'] = "Good shot execution with room for improvement in specific areas."
        else:
            self.evaluation['feedback']['overall'] = "Excellent shot execution. Continue to refine your technique for consistency."
        
        # Determine skill grade
        if self.evaluation['scores']['overall'] < 5:
            self.evaluation['skill_grade'] = "Beginner"
        elif self.evaluation['scores']['overall'] < 8:
            self.evaluation['skill_grade'] = "Intermediate"
        else:
            self.evaluation['skill_grade'] = "Advanced"
        
        return self.evaluation
    
    def save_evaluation(self):
        """Save the evaluation to a JSON file"""
        output_path = os.path.join(self.config['output_dir'], self.config['evaluation_file'])
        with open(output_path, 'w') as f:
            json.dump(self.evaluation, f, indent=4)
        print(f"Evaluation saved to {output_path}")
    
    def process_video(self):
        """Process the video and generate analysis"""
        # Download YouTube video if URL is provided
        if self.config['video_url'].startswith('http'):
            input_path = self.download_youtube_video(self.config['video_url'])
        else:
            input_path = self.config['video_url']
        
        # Open video
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            print(f"Error: Could not open video {input_path}")
            return False
        
        # Get video properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.frame_count = frame_count
        
        print(f"Processing video: {width}x{height}, {fps} FPS, {frame_count} frames")
        
        # Create output video writer
        output_path = os.path.join(self.config['output_dir'], self.config['output_video'])
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Process each frame
        frame_idx = 0
        start_time = time.time()
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_start_time = time.time()
            
            # Convert to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process with MediaPipe
            results = pose.process(rgb_frame)
            
            # Convert back to BGR for OpenCV
            annotated_frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
            
            # Extract landmarks
            landmarks = None
            if results.pose_landmarks:
                landmarks = results.pose_landmarks.landmark
            
            # Calculate metrics
            metrics = {
                'front_elbow_angle': self.calculate_front_elbow_angle(landmarks),
                'spine_lean': self.calculate_spine_lean(landmarks),
                'head_knee_alignment': self.calculate_head_knee_alignment(landmarks),
                'front_foot_direction': self.calculate_front_foot_direction(landmarks)
            }
            
            # Store metrics history
            for key, value in metrics.items():
                if value is not None:
                    self.metrics_history[key].append(value)
            
            # Detect shot phase
            self.current_phase = self.detect_shot_phase(landmarks, frame_idx)
            phase_name = list(SHOT_PHASES.keys())[self.current_phase]
            
            # Detect contact moment
            self.detect_contact_moment(landmarks, frame_idx)
            
            # Generate feedback
            feedback = self.generate_feedback(metrics)
            self.feedback_messages = feedback
            
            # Draw pose skeleton
            if self.config['show_skeleton'] and landmarks:
                annotated_frame = self.draw_pose_skeleton(annotated_frame, results.pose_landmarks)
            
            # Draw metrics overlay
            if self.config['show_metrics']:
                annotated_frame = self.draw_metrics_overlay(annotated_frame, metrics, phase_name)
            
            # Draw feedback overlay
            if self.config['show_feedback']:
                annotated_frame = self.draw_feedback_overlay(annotated_frame, feedback)
            
            # Mark contact moment
            if self.contact_frame is not None and frame_idx == self.contact_frame:
                cv2.putText(annotated_frame, "CONTACT!", (width//2 - 100, height//2), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
            
            # Write frame to output video
            out.write(annotated_frame)
            
            # Calculate processing time
            frame_time = time.time() - frame_start_time
            self.processing_times.append(frame_time)
            
            # Print progress
            if frame_idx % 10 == 0:
                elapsed = time.time() - start_time
                fps_processing = frame_idx / elapsed if elapsed > 0 else 0
                print(f"Processed frame {frame_idx}/{frame_count} ({100*frame_idx/frame_count:.1f}%) - {fps_processing:.1f} FPS")
            
            frame_idx += 1
        
        # Release resources
        cap.release()
        out.release()
        
        # Calculate average processing FPS
        avg_time = np.mean(self.processing_times)
        avg_fps = 1.0 / avg_time if avg_time > 0 else 0
        print(f"Average processing speed: {avg_fps:.1f} FPS")
        
        # Generate and save evaluation
        self.evaluate_shot()
        self.save_evaluation()
        
        print(f"Analysis complete. Output video saved to {output_path}")
        return True

def main():
    # Create output directory if it doesn't exist
    os.makedirs(CONFIG['output_dir'], exist_ok=True)
    
    # Initialize analyzer
    analyzer = CricketAnalyzer(CONFIG)
    
    # Process video
    analyzer.process_video()

if __name__ == "__main__":
    main()