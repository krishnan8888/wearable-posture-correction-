# Wearable Training System (Laptop Version)

A real-time movement analysis and training feedback system that runs on your laptop.

## Features

- 📊 **Real-time sensor data processing** from ESP32/XIAO devices
- 🎯 **Dynamic Time Warping (DTW)** for movement comparison
- 👨‍🏫 **Trainer interface** for creating movement templates
- 🏃‍♂️ **Trainee interface** for practice and feedback
- 📈 **Live progress tracking** and performance analytics
- 💻 **Beautiful web interface** with responsive design

## Quick Start

### Prerequisites

- Python 3.8 or higher
- ESP32/XIAO device with sensors (optional for testing)

### Installation & Run

1. **Download/extract** this folder to your laptop
2. **Open terminal/command prompt** in the project folder
3. **Run the application:**

```bash
python run.py
```

That's it! The script will:
- Install all required packages
- Create necessary directories  
- Start the web application
- Open your browser automatically

### Access the Application

Once running, open your browser to: **http://localhost:8000**

## Usage

### 🎯 Dashboard
- View real-time sensor data
- Monitor system status
- Quick access to trainer/trainee modes

### 👨‍🏫 Trainer Mode
- Create movement templates by recording expert demonstrations
- Manage existing templates
- Monitor sensor data in real-time

### 🏃‍♂️ Trainee Mode  
- Select a template to practice against
- Receive real-time feedback and scoring
- Track progress over multiple sessions

## Sensor Data Format

Your ESP32/XIAO device should send JSON data in this format:

```json
{
  "id": 12345,
  "ts": 1695845771234,
  "flex": [0.12, 0.34, 0.56, 0.78, 0.22], 
  "wrist": {"accel": [0.01, -0.98, 0.05], "gyro": [0.5, -1.2, 0.1]},
  "ankle": {"accel": [0.02, -0.15, 0.98], "gyro": [0.1, -0.3, 0.8]},
  "shoulder": {"accel": [0.05, -0.92, 0.12], "gyro": [0.2, -0.8, 0.3]},
  "meta": {"fw": "v1.1", "sample_rate": 10, "device": "ESP32-S3"}
}
```

Send this to: **POST http://localhost:8000/api/sensor-data**

## Testing Without Hardware

The system includes built-in test functionality:
1. Go to the Dashboard
2. Click "Test Sensors" button
3. Observe real-time data simulation

## Troubleshooting

### Port Already in Use
If port 8000 is busy, edit `run.py` and change the port number:
```python
uvicorn.run("app:app", host="0.0.0.0", port=8001, reload=True)
```

### Package Installation Issues
Install packages manually:
```bash
pip install fastapi uvicorn numpy scipy numba jinja2
```

### Browser Doesn't Open
Manually navigate to: http://localhost:8000

## File Structure

```
wearable_training/
├── app.py                 # Main application
├── run.py                 # Deployment script  
├── requirements.txt       # Python packages
├── core/                  # Core processing modules
├── utils/                 # Utility functions
├── templates/             # Web UI templates
├── data/                  # Templates and logs storage
└── README.md             # This file
```

## API Endpoints

- **POST /api/sensor-data** - Receive sensor data
- **GET /api/system/status** - System status
- **GET /api/templates** - List templates
- **POST /api/templates/{name}** - Create template
- **POST /api/evaluate** - Evaluate movement
- **WebSocket /ws** - Real-time updates

## Support

For issues or questions:
1. Check the browser console for errors
2. Verify sensor data format matches specification
3. Ensure Python version compatibility (3.8+)

---

**🎉 Ready to start training with real-time movement analysis!**
