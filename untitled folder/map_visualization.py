"""
Create a map visualization of all monitoring stations using data from station_data_raw_split
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import glob
import os

print("Loading station location data...")
locations = pd.read_csv('cpcb_station_location.csv')
print(f"Loaded {len(locations)} stations from location CSV")

print("\nLoading data from station_data_raw_split folder...")
all_files = glob.glob('station_data_raw_split/*.csv')
print(f"Found {len(all_files)} CSV files")

# Load all station data and get basic statistics
station_stats = []
for file in all_files:
    try:
        df = pd.read_csv(file)
        if 'station_id' in df.columns and len(df) > 0:
            station_id = int(df['station_id'].iloc[0])
            station_name = df['station_name'].iloc[0] if 'station_name' in df.columns else os.path.basename(file)
            
            # Get statistics for BOD if available
            bod_mean = df['BOD'].mean() if 'BOD' in df.columns else None
            bod_max = df['BOD'].max() if 'BOD' in df.columns else None
            records = len(df)
            
            station_stats.append({
                'station_id': station_id,
                'station_name': station_name,
                'records': records,
                'bod_mean': bod_mean,
                'bod_max': bod_max
            })
    except Exception as e:
        print(f"Error processing {file}: {e}")

stats_df = pd.DataFrame(station_stats)
print(f"\nProcessed {len(stats_df)} stations successfully")

# Merge with location data
map_data = locations.merge(stats_df, on='station_id', how='left', suffixes=('', '_data'))
map_data = map_data.dropna(subset=['latitude', 'longitude'])

# Use station_name from locations, fall back to station_name_data
if 'station_name_data' in map_data.columns:
    map_data['display_name'] = map_data['station_name'].combine_first(map_data['station_name_data'])
else:
    map_data['display_name'] = map_data['station_name']

print(f"\n{len(map_data)} stations have valid coordinates")

# Create an interactive map with Plotly
fig = go.Figure()

# Add markers for each station
fig.add_trace(go.Scattermapbox(
    lat=map_data['latitude'],
    lon=map_data['longitude'],
    mode='markers',
    marker=dict(
        size=15,
        color='#1f77b4',
        opacity=0.8,
        symbol='circle'
    ),
    text=map_data.apply(lambda row: 
        f"<b>{row['display_name']}</b><br>" +
        f"Station Code: {row['station_code']}<br>" +
        f"Location: ({row['latitude']:.4f}, {row['longitude']:.4f})<br>" +
        (f"Records: {int(row['records'])}<br>" if pd.notna(row['records']) else "") +
        (f"BOD Mean: {row['bod_mean']:.2f} mg/L<br>" if pd.notna(row['bod_mean']) else "") +
        (f"BOD Max: {row['bod_max']:.2f} mg/L" if pd.notna(row['bod_max']) else ""),
        axis=1
    ),
    hoverinfo='text',
    name='Monitoring Stations'
))

# Update layout
fig.update_layout(
    title={
        'text': f'Ganga River Monitoring Stations<br><sub>{len(map_data)} stations with data</sub>',
        'x': 0.5,
        'xanchor': 'center',
        'font': {'size': 20, 'color': '#1f77b4'}
    },
    mapbox=dict(
        style='open-street-map',
        center=dict(lat=map_data['latitude'].mean(), lon=map_data['longitude'].mean()),
        zoom=4.5
    ),
    height=700,
    margin=dict(l=0, r=0, t=80, b=0),
    hovermode='closest'
)

# Save as HTML
output_file = 'station_map_visualization.html'
fig.write_html(output_file)
print(f"\n✅ Map saved as '{output_file}'")
print(f"📊 Open the file in your browser to view the interactive map")

# Also show in default browser
fig.show()

# Create a second map with BOD mean coloring
if map_data['bod_mean'].notna().sum() > 0:
    print("\nCreating BOD-colored map...")
    
    fig2 = px.scatter_mapbox(
        map_data.dropna(subset=['bod_mean']),
        lat='latitude',
        lon='longitude',
        color='bod_mean',
        size='records',
        hover_name='display_name',
        hover_data={
            'station_code': True,
            'bod_mean': ':.2f',
            'bod_max': ':.2f',
            'records': True,
            'latitude': ':.4f',
            'longitude': ':.4f'
        },
        color_continuous_scale='RdYlGn_r',
        size_max=20,
        zoom=4.5,
        height=700,
        title=f'BOD Distribution Across Monitoring Stations<br><sub>Color: Mean BOD, Size: Number of Records</sub>'
    )
    
    fig2.update_layout(
        mapbox_style='open-street-map',
        margin=dict(l=0, r=0, t=80, b=0)
    )
    
    output_file2 = 'station_map_bod_distribution.html'
    fig2.write_html(output_file2)
    print(f"✅ BOD map saved as '{output_file2}'")
    fig2.show()

# Print summary statistics
print("\n" + "="*70)
print("STATION SUMMARY")
print("="*70)
print(f"Total stations with coordinates: {len(map_data)}")
print(f"Total records across all stations: {map_data['records'].sum():,.0f}")
if map_data['bod_mean'].notna().sum() > 0:
    print(f"\nBOD Statistics:")
    print(f"  Average BOD (mean): {map_data['bod_mean'].mean():.2f} mg/L")
    print(f"  Min BOD (mean): {map_data['bod_mean'].min():.2f} mg/L")
    print(f"  Max BOD (mean): {map_data['bod_mean'].max():.2f} mg/L")

print("\nStations by state:")
if 'state' in map_data.columns:
    state_counts = map_data.groupby('station_code').first()['state'].value_counts() if 'state' in map_data.columns else None
    for state, count in state_counts.items() if state_counts is not None else []:
        print(f"  {state}: {count} stations")
else:
    print("  State information not available")

print("="*70)
print("\n🗺️  Interactive maps have been created and should open in your browser!")
print(f"📁 Files saved: {output_file}, {output_file2 if map_data['bod_mean'].notna().sum() > 0 else ''}")
