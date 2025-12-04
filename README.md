# Traffic Sign Recognition App

Basic Android app for real-time traffic sign recognition using camera feed.

## Setup

1. Open project in Android Studio

2. Sync Gradle files (File → Sync Project with Gradle Files)

3. Connect Android device or start emulator

4. Run the app (Run → Run 'app' or Shift+F10)

## ML Model Integration

To integrate your ML model:

1. Add your model file (`.tflite` or similar) to `app/src/main/assets/`

2. Update `TSRRepository.kt`:

   ```kotlin
   suspend fun detectSignsInFrame(bitmap: Bitmap): List<TrafficSign> {
       // Load and run your ML model here
       // Convert model output to TrafficSign objects
       return detectedSigns
   }
   ```

3. The app will automatically display detections with bounding boxes and labels

## Permissions

- `CAMERA`: Required for live camera feed

## Build Configuration

- **Min SDK**: 24 (Android 7.0)

- **Target SDK**: 34 (Android 14)

- **Compile SDK**: 34

- **Kotlin**: 1.9.20

- **Gradle**: 8.2

## Notes

- The app currently returns empty detections until ML model is integrated

- Camera preview works on both physical devices and emulators

- Text-to-speech uses device's default language

- All UI elements use navy blue color scheme

## Model Training and Testing
1. **Create & Activate a Python Virtual Environment**  
**Python version 3.9-3.12 is required because of torchvision**

Windows  
```
py -3.11 -m venv venv  
venv\Scripts\activate  
```
Mac/Linux  
```
python3 -m venv venv  
source venv/bin/activate
```
2. **Install Dependencies**  
`pip install -r requirements.txt`  

3. **(Optional) Install PyTorch with CUDA GPU Support**  
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121` - replace with a compatible version for your gpu  

4. **Prepare dataset**  
Automatically downloads and organizes dataset into yolo compatible format  
`cd model`  
`python prepare_dataset.py`  

5. **Train the model**  
`python train.py`  

6. **Run Inference**  
outputs model results on the test images into results.csv  
`python inference.py`  

7. **Evaluate Model Performance**  
`python test.py`

8. **Export the trained model to onnx**  
`python export_to_onnx.py --weights_path runs/traffic_sign_yolo/exp1/weights/best.pt --output_dir exports --opset 12`



