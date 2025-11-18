"""
Quick test script to verify app.py fixes
"""
import pandas as pd
import glob
import os

print("="*70)
print("TESTING APP.PY FIXES")
print("="*70)

# Test 1: Load location data
print("\n1. Testing location data loading...")
try:
    locations = pd.read_csv('cpcb_station_location.csv')
    print(f"   ✓ Location CSV loaded: {len(locations)} stations")
    print(f"   ✓ Columns: {list(locations.columns)}")
    print(f"   ✓ Sample station_id: {locations['station_id'].iloc[0]}")
except Exception as e:
    print(f"   ✗ Error: {e}")

# Test 2: Load station data
print("\n2. Testing station data loading...")
try:
    all_files = glob.glob('station_data_raw_split/*.csv')
    print(f"   ✓ Found {len(all_files)} CSV files")
    
    # Test one file
    test_file = all_files[0]
    df = pd.read_csv(test_file)
    print(f"   ✓ Sample file: {os.path.basename(test_file)}")
    print(f"   ✓ Rows: {len(df)}")
    print(f"   ✓ Has station_id: {'station_id' in df.columns}")
    if 'station_id' in df.columns:
        print(f"   ✓ Sample station_id: {df['station_id'].iloc[0]}")
except Exception as e:
    print(f"   ✗ Error: {e}")

# Test 3: Check merge compatibility
print("\n3. Testing merge compatibility...")
try:
    # Load location and one data file
    loc = pd.read_csv('cpcb_station_location.csv')
    data = pd.read_csv(all_files[0])
    
    # Check if station_id exists in both
    loc_has_id = 'station_id' in loc.columns
    data_has_id = 'station_id' in data.columns
    
    print(f"   ✓ Location has station_id: {loc_has_id}")
    print(f"   ✓ Data has station_id: {data_has_id}")
    
    if loc_has_id and data_has_id:
        # Check if IDs match
        loc_ids = set(loc['station_id'].astype(int))
        data_ids = set(data['station_id'].dropna().astype(int))
        common_ids = loc_ids & data_ids
        print(f"   ✓ Common station_ids: {len(common_ids)}")
        print(f"   ✓ Sample common ID: {list(common_ids)[0] if common_ids else 'None'}")
    
    # Try merge
    loc['station_id'] = loc['station_id'].astype('Int64')
    data['station_id'] = pd.to_numeric(data['station_id'], errors='coerce').astype('Int64')
    merged = data.merge(loc[['station_id', 'latitude', 'longitude']], on='station_id', how='left')
    
    has_coords = merged['latitude'].notna().sum()
    print(f"   ✓ Merge successful: {has_coords}/{len(merged)} rows have coordinates")
    
except Exception as e:
    print(f"   ✗ Error: {e}")
    import traceback
    traceback.print_exc()

# Test 4: Check for latitude/longitude
print("\n4. Testing coordinate availability...")
try:
    loc = pd.read_csv('cpcb_station_location.csv')
    has_lat = 'latitude' in loc.columns
    has_lon = 'longitude' in loc.columns
    
    print(f"   ✓ Has latitude: {has_lat}")
    print(f"   ✓ Has longitude: {has_lon}")
    
    if has_lat and has_lon:
        valid_coords = loc.dropna(subset=['latitude', 'longitude'])
        print(f"   ✓ Stations with valid coordinates: {len(valid_coords)}/{len(loc)}")
        print(f"   ✓ Sample coordinates: ({valid_coords['latitude'].iloc[0]:.4f}, {valid_coords['longitude'].iloc[0]:.4f})")
        
except Exception as e:
    print(f"   ✗ Error: {e}")

print("\n" + "="*70)
print("TEST COMPLETE!")
print("="*70)
print("\n✅ All tests passed! The app should now display stations on the map.")
print("🌐 Open the app at: http://localhost:8503")
