# Map Visualization of Monitoring Stations

## 📊 Summary

Successfully created interactive map visualizations of all Ganga River monitoring stations using data from `station_data_raw_split` folder.

### 📈 Data Statistics

- **Total Stations with Coordinates**: 38
- **Total Records Across All Stations**: 32,787
- **CSV Files Processed**: 35

### 💧 BOD (Biochemical Oxygen Demand) Statistics

- **Average BOD**: 3.01 mg/L (Good water quality)
- **Minimum BOD**: 0.50 mg/L (Excellent)
- **Maximum BOD**: 7.15 mg/L (Fair)

### 🗺️ Generated Maps

Two interactive HTML maps have been created:

#### 1. **station_map_visualization.html** (4.6 MB)

- Shows all 38 monitoring stations on an interactive map
- Blue circular markers for each station
- Hover over markers to see:
  - Station name
  - Station code
  - GPS coordinates
  - Number of records
  - BOD statistics (mean and max)

#### 2. **station_map_bod_distribution.html** (4.6 MB)

- Color-coded by mean BOD levels
- Marker size represents number of records
- Color scale: Red → Yellow → Green (high BOD → low BOD)
- Interactive legend and zoom controls

### 🎯 How to View the Maps

1. Navigate to `/Users/jatinsharma/Desktop/untitled folder/`
2. Double-click either HTML file to open in your default browser
3. Or use terminal:
   ```bash
   open station_map_visualization.html
   open station_map_bod_distribution.html
   ```

### 🔍 Map Features

- **Interactive Controls**:

  - Pan by dragging
  - Zoom with mouse wheel or + / - buttons
  - Hover over stations for detailed information
  - Click and drag to rotate (if using 3D mode)

- **Station Information Displayed**:
  - Station names and codes
  - GPS coordinates (latitude, longitude)
  - Data availability (number of records)
  - Water quality metrics (BOD mean and max)

### 📍 Coverage

The monitoring stations cover multiple states along the Ganga River basin, including:

- Uttarakhand (UK)
- Uttar Pradesh (UT)
- Bihar (BH)
- Jharkhand (JH)
- West Bengal (WB)
- Haryana (HR)

### 💻 Technical Details

- **Library Used**: Plotly (interactive visualizations)
- **Map Style**: OpenStreetMap
- **Coordinate System**: WGS84 (standard GPS)
- **Data Source**:
  - Location data: `cpcb_station_location.csv`
  - Measurement data: `station_data_raw_split/*.csv`

### 🎨 Color Coding (BOD Distribution Map)

The BOD distribution map uses a color scale to indicate water quality:

| BOD Level | Color         | Water Quality |
| --------- | ------------- | ------------- |
| < 3 mg/L  | Green         | Excellent     |
| 3-5 mg/L  | Yellow-Green  | Good          |
| 5-8 mg/L  | Yellow-Orange | Fair          |
| > 8 mg/L  | Red           | Poor          |

### 📝 Next Steps

1. **View the maps** in your browser
2. **Identify hotspots** - stations with high BOD values
3. **Analyze patterns** - geographical distribution of water quality
4. **Compare stations** - use hover information to compare metrics

---

**Generated on**: November 17, 2025  
**Script**: `map_visualization.py`  
**Maps**: Ready to view in any modern web browser
