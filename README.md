# 🐛 InsectDetection_opencv

> Real-time insect tracking and behavior analysis system using computer vision

[🇹🇷 Türkçe açıklama için aşağı kaydırın](#türkçe-açıklama)

## 📋 Overview

**InsectDetection_opencv** is a real-time computer vision application designed for entomological research and pest control studies. The system tracks multiple insects simultaneously, analyzes their movement patterns relative to a chemical attractant or stimulus, and generates comprehensive visual and statistical data for scientific analysis.

## ✨ Features

### Core Capabilities
- 🎯 **Interactive Chemical Center Marking**: Click-to-select interface for defining the attractant/repellent location
- 👁️ **Real-time Multi-Object Tracking**: Tracks up to 100 insects simultaneously with unique persistent IDs
- 📏 **Distance Measurement**: Continuous Euclidean distance calculation from each insect to the chemical center
- 🔥 **Heatmap Generation**: Visual representation of insect activity patterns over time
- 📊 **Live Graphing**: Real-time matplotlib visualization of distance-time relationships
- 💾 **Automated Recording**: Periodic snapshot capture (every 3 seconds) with timestamps
- 📈 **Data Export**: Automatic Excel export with complete tracking data

### Technical Features
- **Advanced Background Subtraction**: KNN algorithm with shadow detection
- **Noise Filtering**: Median blur and morphological operations
- **Smart Object Matching**: 50-pixel proximity threshold for ID persistence
- **Warm-up Period**: 1-second stabilization to prevent false detections
- **Track History**: Stores last 20 positions per object using efficient deque structure

## 🛠️ Technologies

- **Python 3.x**
- **OpenCV (cv2)**: Computer vision and video processing
- **NumPy**: Numerical operations and array manipulation
- **Matplotlib**: Real-time plotting and visualization
- **Pandas**: Data export to Excel format
- **SciPy**: Gaussian filtering for heatmap smoothing

## 📦 Requirements

```bash
pip install opencv-python numpy matplotlib pandas scipy openpyxl
```

### Detailed Dependencies
```txt
opencv-python>=4.5.0
numpy>=1.19.0
matplotlib>=3.3.0
pandas>=1.1.0
scipy>=1.5.0
openpyxl>=3.0.0
```

## 🚀 Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/EmrullahAydogan/InsectDetection_opencv.git
   cd InsectDetection_opencv
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

   Or install manually:
   ```bash
   pip install opencv-python numpy matplotlib pandas scipy openpyxl
   ```

3. **Run the application**
   ```bash
   python main.py
   ```

## 📖 Usage

### Step-by-Step Guide

1. **Launch the application**
   ```bash
   python main.py
   ```

2. **Mark the Chemical Center**
   - A window will open showing the first frame
   - Click on the location of your chemical attractant/repellent
   - This point will be used as the reference for all distance measurements

3. **Observation Phase**
   - The system will track insects automatically
   - Green rectangles indicate detected insects
   - Each insect receives a unique ID (displayed in red)
   - Distance from chemical center is shown in green text
   - The chemical center is marked with a black dot

4. **Real-time Monitoring**
   - A matplotlib window displays distance-time graphs
   - Each insect is represented by a different colored line
   - Heatmap overlay shows cumulative activity patterns

5. **Exit and Save**
   - Press **'q'** to quit
   - Data will be automatically exported to Excel
   - Final distance plot will be saved as PNG

### Sample Videos

The repository includes two sample videos for testing:
- `bugs1.mp4` (18.8 MB)
- `bugs2.mp4` (19.9 MB)

To use a video file instead of webcam, modify line 32 in `main.py`:
```python
# Change from:
cap = cv2.VideoCapture(0)

# To:
cap = cv2.VideoCapture('bugs1.mp4')
```

## 📁 Output Files

The application automatically creates the following files and folders:

### Folders
- `heatmap_records/` - Pure heatmap visualizations
- `heatmap_overlay_records/` - Heatmap overlaid on original video frames

### Files
1. **Heatmap Images** (every 3 seconds)
   - `YYYY-MM-DD_HH-MM-SS.png` (pure heatmap)
   - `YYYY-MM-DD_HH-MM-SS_heatmap_overlay.png` (video with overlay)

2. **Distance Plot**
   - `insect_distance_plot_YYYY-MM-DD_HH-MM-SS.png`
   - Multi-line graph showing distance vs. time for all tracked insects

3. **Excel Data Export**
   - `insect_tracking_data.xlsx`
   - Columns: Object ID, Time, Distance
   - Contains all tracking data points (recorded at 1-second intervals)

## ⚙️ Configuration

All parameters are defined in `main.py` and can be modified as needed:

| Parameter | Line | Default Value | Description |
|-----------|------|---------------|-------------|
| Video Source | 32 | `0` (webcam) | Change to file path for video files |
| Minimum Area | 95 | `150` pixels | Minimum contour area to detect |
| Warm-up Duration | 46 | `1` second | Background stabilization period |
| Matching Threshold | 114 | `50` pixels | Max distance for ID matching |
| Track History | 120 | `20` positions | Number of positions stored per insect |
| Record Interval | 63 | `3` seconds | Time between snapshot recordings |
| Heatmap Blur Sigma | 145 | `10` | Gaussian blur intensity for heatmap |
| Data Record Interval | 124 | `1` second | Time between distance measurements |

### Example Customization

To increase sensitivity to smaller insects:
```python
# Line 95
if cv2.contourArea(contour) < 50:  # Changed from 150 to 50
    continue
```

To use a video file:
```python
# Line 32
cap = cv2.VideoCapture('path/to/your/video.mp4')
```

## 🔬 Use Cases

- **Entomology Research**: Study insect attraction/repulsion to chemicals
- **Pest Control Testing**: Evaluate effectiveness of attractants or repellents
- **Behavioral Studies**: Analyze insect movement patterns and preferences
- **Agricultural Research**: Monitor insect activity in controlled environments
- **Educational Demonstrations**: Teach computer vision and object tracking concepts

## 📊 How It Works

### Detection Pipeline

1. **Background Subtraction**
   - Uses KNN (K-Nearest Neighbors) algorithm
   - Detects shadows to avoid false positives

2. **Noise Reduction**
   - Median blur (5x5 kernel)
   - Morphological closing operation

3. **Contour Detection**
   - Finds external contours
   - Filters by minimum area (150 pixels)

4. **Object Tracking**
   - Calculates centroid of each contour
   - Matches objects across frames using proximity
   - Assigns persistent IDs

5. **Distance Calculation**
   - Euclidean distance: `sqrt((x1-x2)² + (y1-y2)²)`

6. **Heatmap Generation**
   - Accumulates insect positions over time
   - Applies Gaussian blur for smooth visualization
   - Normalizes and applies jet colormap

## 🎯 Keyboard Controls

| Key | Action |
|-----|--------|
| **Left Mouse Click** | Mark chemical center (initial setup) |
| **q** | Quit and export data |

## 🤝 Contributing

Contributions are welcome! Here are some ways you can contribute:

- Report bugs and issues
- Suggest new features
- Improve documentation
- Submit pull requests

## 📄 License

This project is open source and available for educational and research purposes.

## 👤 Author

**Emrullah Aydoğan**

## 🙏 Acknowledgments

- Built with OpenCV computer vision library
- Inspired by entomological research needs
- Sample videos included for testing purposes

---

## 🇹🇷 Türkçe Açıklama

### Genel Bakış

**InsectDetection_opencv**, böcek davranışlarını gerçek zamanlı olarak izleyen ve analiz eden bir bilgisayarlı görü uygulamasıdır. Sistem, kimyasal bir çekici veya kovucuya karşı böceklerin hareketlerini takip eder ve bilimsel analiz için görsel ve istatistiksel veriler üretir.

### Temel Özellikler

- 🎯 **İnteraktif Kimyasal Merkez Seçimi**: Fare ile çekici/kovucu konumunu işaretleme
- 👁️ **Çoklu Nesne Takibi**: Aynı anda 100'e kadar böceği benzersiz kimliklerle takip etme
- 📏 **Mesafe Ölçümü**: Her böceğin kimyasal merkeze olan mesafesinin sürekli hesaplanması
- 🔥 **Isı Haritası**: Böcek aktivite paternlerinin görsel gösterimi
- 📊 **Canlı Grafik**: Mesafe-zaman ilişkilerinin gerçek zamanlı görselleştirilmesi
- 💾 **Otomatik Kayıt**: 3 saniyede bir otomatik görüntü kaydetme
- 📈 **Veri Dışa Aktarma**: Takip verilerinin otomatik Excel'e aktarılması

### Kurulum

```bash
git clone https://github.com/EmrullahAydogan/InsectDetection_opencv.git
cd InsectDetection_opencv
pip install opencv-python numpy matplotlib pandas scipy openpyxl
python main.py
```

### Kullanım

1. Programı çalıştırın: `python main.py`
2. İlk karede kimyasal merkeze tıklayın
3. Sistem otomatik olarak böcekleri takip edecek
4. Çıkmak için **'q'** tuşuna basın
5. Veriler otomatik olarak Excel'e ve PNG'ye kaydedilecek

### Çıktı Dosyaları

- **Isı Haritası Görüntüleri**: `heatmap_records/` klasöründe
- **Overlay Görüntüleri**: `heatmap_overlay_records/` klasöründe
- **Mesafe Grafiği**: `insect_distance_plot_[tarih].png`
- **Excel Verisi**: `insect_tracking_data.xlsx`

### Kullanım Alanları

- Entomoloji araştırmaları
- Haşere kontrolü testleri
- Davranışsal çalışmalar
- Tarımsal araştırmalar
- Eğitim amaçlı demonstrasyonlar

---

## 📞 Contact / İletişim

For questions, suggestions, or collaboration opportunities, please open an issue or contact the repository owner.

Sorular, öneriler veya işbirliği fırsatları için lütfen bir issue açın veya repository sahibiyle iletişime geçin.
