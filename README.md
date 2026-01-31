# AthleteRise – AI-Powered Cricket Analytics

## Real-Time Cover Drive Analysis

This project analyzes cricket batting technique in real-time, specifically focusing on the cover drive shot. It processes video input, performs pose estimation frame-by-frame, calculates biomechanical metrics, and provides feedback on technique.


https://github.com/user-attachments/assets/a830cc20-18bb-43e7-9387-02370e5f82f4



## Features

- **Full Video Processing**: Processes the entire video in real-time (local `input.mp4` by default)
- **Pose Estimation**: Uses MediaPipe to extract key body joint positions
- **Biomechanical Analysis**: Calculates critical metrics like elbow angle, spine lean, head position, and foot direction
- **Shot Phase Detection**: Identifies different phases of the cricket shot
- **Real-time Feedback**: Provides visual feedback on technique during video playback
- **Final Evaluation**: Generates a comprehensive evaluation with scores and actionable feedback

## Setup Instructions

### Prerequisites

- Python 3.8 or higher
- Pip package manager

### Installation

1. Clone this repository or download the source code

2. Create a virtual environment (recommended):
   ```
   python -m venv venv
   ```

3. Activate the virtual environment:
   - Windows: `venv\Scripts\activate`
   - macOS/Linux: `source venv/bin/activate`

4. Install the required dependencies:
   ```
   pip install -r requirements.txt
   ```

### Running the Analysis

1. Run the main script:
   ```
   python cover_drive_analysis_realtime.py
   ```

2. The script will:
   - Use the local input video at `input.mp4` by default (or the path provided in `CONFIG['video_url']`)
   - Process the video frame-by-frame
   - Generate an annotated video with overlays in the `output` directory
   - Create an evaluation file with scores and feedback

## Output

- **Annotated Video**: `output/annotated_video.mp4` - The original video with pose skeleton, metrics, and feedback overlays
- **Evaluation File**: `output/evaluation.json` - A JSON file containing scores, feedback, and metrics

### Watch the Output

- Open the processed video directly from the output folder:
  - Windows Explorer: navigate to `output` and double-click `annotated_video.mp4`
  - Or open via full path: `c:\Users\pulse\OneDrive\Documents\AI_interviewer\Assignment\output\annotated_video.mp4`

## Configuration

You can modify the configuration settings in the `CONFIG` dictionary at the top of the `cover_drive_analysis_realtime.py` file:

- `video_url`: Path to the local video (e.g., `c:\\Users\\pulse\\OneDrive\\Documents\\AI_interviewer\\Assignment\\input.mp4`) or a YouTube URL
- `output_dir`: Directory for output files
- `thresholds`: Biomechanical thresholds for technique evaluation

## Assumptions and Limitations

1. **Right-Handed Batsman**: The current implementation assumes a right-handed batsman. For left-handed batsmen, the code would need to be adjusted.

2. **Camera Angle**: The analysis works best with a side-on camera angle that clearly shows the batsman's full body.

3. **Pose Estimation Accuracy**: The accuracy of the analysis depends on MediaPipe's pose estimation, which may struggle in low-light conditions or with occlusions.

4. **Shot Phase Detection**: The current implementation uses simple heuristics for phase detection. A more sophisticated approach would use joint velocities and machine learning.

5. **Processing Speed**: Depending on your hardware, processing may not achieve real-time performance. The code reports the average processing FPS.
6. **Results**:[output/annotated_video.mp4](https://github.com/easycodewithme/CricketAI/blob/3e35c543fa4beff257312c1536591631f779af76/output/annotated_video.mp4)

## Advanced Features (Implemented)

- **Shot Phase Segmentation**: Detects different phases of the cricket shot
- **Contact Moment Detection**: Identifies the likely moment of bat-ball contact
- **Skill Grade Prediction**: Classifies the shot as Beginner, Intermediate, or Advanced

## Future Improvements

- Implement bat tracking for swing path analysis
- Add temporal smoothness metrics and visualization
- Create a Streamlit web interface for easier use
- Implement reference comparison with ideal technique
- Generate PDF/HTML reports with visualizations
