# Traffic Optimization System

A comprehensive traffic management system with **advanced emergency vehicle detection** and **priority-based signal management**.

## 🚨 Enhanced Features

### 1. **Multi-Stage Emergency Vehicle Detection**

#### **Ambulance Detection** 🚑
- **YOLO-based detection**: Primary detection using YOLOv8x model
- **Color-based detection**: White color analysis (HSV: 0-180, 0-30, 200-255)
- **Threshold**: 20% white pixel ratio in vehicle bounding box
- **Priority Level**: 1 (HIGHEST)

#### **Fire Truck Detection** 🚒
- **YOLO-based detection**: Detects fire trucks and fire engines
- **Color-based detection**: Red color analysis (HSV: 0-10 & 160-180, 100-255, 100-255)
- **Threshold**: 20% red pixel ratio in vehicle bounding box
- **Priority Level**: 2

#### **Police Car Detection** 🚓
- **YOLO-based detection**: Detects police cars and police vehicles
- **Color-based detection**: Blue color analysis (HSV: 100-130, 100-255, 100-255)
- **Threshold**: 15% blue pixel ratio in vehicle bounding box
- **Priority Level**: 3

### 2. **Priority-Based Traffic Signal Management**

#### **Priority Hierarchy**
```
Priority 1: Ambulance (IMMEDIATE)
Priority 2: Fire Truck (URGENT)
Priority 3: Police Car (HIGH)
Priority 4: Bus (MEDIUM)
Priority 5: Truck (NORMAL)
Priority 6: Car/Motorcycle/Bicycle (NORMAL)
```

#### **Signal Management Logic**
1. **Roads are sorted by priority** (not by traffic density)
2. **Ambulance roads get green signal FIRST**, regardless of position
3. **Fire truck roads go second**
4. **Police car roads go third**
5. **Normal traffic roads go last**

#### **Time Allocation**
- Ambulance: 8 seconds per vehicle
- Fire Truck: 7 seconds per vehicle
- Police Car: 6 seconds per vehicle
- Bus: 2 seconds per vehicle
- Truck: 2 seconds per vehicle
- Car/Motorcycle: 1 second per vehicle

### 3. **Visual Indicators**

#### **Result Page**
- **Red border**: Ambulance detected
- **Orange border**: Fire truck detected
- **Blue border**: Police car detected
- **Priority badges**: Display vehicle type and priority level

#### **Traffic Management Dashboard**
- **Color-coded borders**: Emergency vehicle indication
- **Alert boxes**: Emergency vehicle notifications
- **Priority labels**: Clear priority level display
- **Animated signals**: Green pulse for active, red for waiting

## 🏗️ Project Structure
```
traffic_optimization/
├── app/
│   ├── services/
│   │   ├── vehicle_detector.py    # Enhanced emergency detection
│   │   ├── accident_detector.py   # Accident detection
│   │   └── camera_manager.py      # Multi-camera management
│   └── main.py                     # Real-time monitoring app
├── templates/
│   ├── upload.html                 # Image upload interface
│   ├── result.html                 # Detection results with priority
│   └── output.html                 # Priority-based signal management
├── config/
│   └── config.yaml                 # System configuration
├── data/
│   └── models/
│       └── yolov8x.pt             # YOLOv8 extra-large model
├── app.py                          # Main batch processing app
├── requirements.txt
└── README.md
```

## 🚀 Setup Instructions

### 1. Create Virtual Environment
```bash
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Linux/Mac
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run Batch Processing Application
```bash
python app.py
```
Access at: `http://localhost:5000`

### 4. Run Real-Time Monitoring System
```bash
python app/main.py
```
Access at: `http://localhost:5000`

## 📊 Detection Technology

### **YOLOv8x Model**
- **Architecture**: Extra-large variant for maximum accuracy
- **Confidence Threshold**: 0.25 (lower for better emergency vehicle detection)
- **IOU Threshold**: 0.45
- **Input Size**: 1280x1280 pixels

### **Color-Based Detection**
- **Color Space**: HSV (Hue, Saturation, Value)
- **Method**: Pixel ratio analysis within bounding boxes
- **Purpose**: Enhance emergency vehicle detection accuracy
- **Fallback**: When YOLO misses emergency vehicles

### **Hybrid Approach**
1. YOLO detects all vehicles
2. Color analysis verifies emergency vehicles
3. Maximum count taken from both methods
4. Results merged for final detection

## 🎯 Usage Workflow

### **Batch Processing (app.py)**
1. Upload 4 road images (one per intersection direction)
2. System detects all vehicles including emergency vehicles
3. Results displayed with priority indicators
4. Click "Proceed to Traffic Management"
5. Watch priority-based signal simulation
6. Ambulance roads get green signal first

### **Real-Time Monitoring (app/main.py)**
1. Add camera streams (RTSP/URL/device)
2. Real-time vehicle detection with color coding
3. Dashboard shows live statistics
4. Analytics page for historical data
5. Emergency alerts triggered automatically

## 🔧 Configuration

Edit `config/config.yaml`:

```yaml
model:
  weights: "data/models/yolov8x.pt"
  confidence_threshold: 0.25  # Lower for better detection
  iou_threshold: 0.45
  classes:
    - "car"
    - "truck"
    - "bus"
    - "ambulance"
    - "fire_truck"
    - "police_car"
```

## 🎨 Color Detection Parameters

### Ambulance (White)
```python
HSV Range: [0-180, 0-30, 200-255]
Threshold: 20% white pixels
```

### Fire Truck (Red)
```python
HSV Range 1: [0-10, 100-255, 100-255]
HSV Range 2: [160-180, 100-255, 100-255]
Threshold: 20% red pixels
```

### Police Car (Blue)
```python
HSV Range: [100-130, 100-255, 100-255]
Threshold: 15% blue pixels
```

## 📈 Performance

- **Detection Speed**: ~0.5-1.5 seconds per image (1280x1280)
- **Accuracy**: Enhanced with dual detection (YOLO + Color)
- **Emergency Vehicle Detection**: High accuracy with color verification
- **Real-time Processing**: 10 FPS with 4 camera streams

## 🔍 Testing

Test with sample images:
```bash
# Place test images in Traffic_images/
# Run app.py and upload images
# Check for emergency vehicle detection
```

## 🛠️ Troubleshooting

### Emergency Vehicles Not Detected
1. Check image quality and lighting
2. Ensure vehicles are clearly visible
3. Verify color thresholds in code
4. Lower confidence threshold if needed

### Model Not Loading
1. Check `data/models/yolov8x.pt` exists
2. Model will auto-download if missing
3. Ensure internet connection for first run

## 📝 API Endpoints (Real-time System)

- `GET /` - Main camera feed page
- `GET /dashboard` - Real-time dashboard
- `GET /analytics` - Analytics page
- `GET /api/cameras` - List active cameras
- `POST /api/cameras/<id>` - Add camera
- `DELETE /api/cameras/<id>` - Remove camera
- `GET /api/dashboard/stats` - Dashboard statistics
- `GET /api/dashboard/priority-alerts` - Emergency alerts

## 🎓 Key Algorithms

### Priority Calculation
```python
def get_road_priority(vehicle_counts):
    if ambulance > 0: return 1
    elif fire_truck > 0: return 2
    elif police_car > 0: return 3
    else: return 4
```

### Signal Management
```python
# Roads sorted by priority
sorted_roads = sort_by_priority(roads)

# Process in order: Ambulance → Fire → Police → Normal
for road in sorted_roads:
    set_green_signal(road)
    wait(estimated_time)
    set_red_signal(road)
```

## 🌟 Advanced Features

- ✅ Multi-stage emergency vehicle detection
- ✅ Priority-based signal management
- ✅ Color-coded visual indicators
- ✅ Real-time camera processing
- ✅ Accident detection
- ✅ Analytics dashboard
- ✅ Emergency service notifications
- ✅ Scalable multi-camera support

## 📄 License

This project is for educational and research purposes.

## 🤝 Contributing

1. Fork the repository
2. Create feature branch
3. Commit changes
4. Push to branch
5. Create Pull Request

## 📧 Support

For issues or questions, please create an issue in the repository.

---

**Built with ❤️ for safer and smarter traffic management**
