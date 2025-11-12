from flask import Flask, render_template, request, jsonify, make_response, send_from_directory
from flask_cors import CORS
import pandas as pd
import os
import json
import threading
import time

app = Flask(__name__)
app.config['TEMPLATES_AUTO_RELOAD'] = True
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0
CORS(app)  # Enable CORS for all routes

# Available datasets
DATASETS = {
    'random_200': {
        'name': 'Random Sample 200',
        'source': 'random_sample_vlm_results_parsed_200.csv',
        'output': 'annotated_random_200.csv'
    },
    'photos_keywords_200': {
        'name': 'Photos with Keywords 200',
        'source': 'photos_with_keywords_vlm_results_parsed_200.csv',
        'output': 'annotated_photos_keywords_200.csv'
    },
    'random_full': {
        'name': 'Random Sample Full',
        'source': 'random_sample_vlm_results_parsed.csv',
        'output': 'annotated_random_full.csv'
    },
    'photos_keywords_full': {
        'name': 'Photos with Keywords Full',
        'source': 'photos_with_keywords_vlm_results_parsed.csv',
        'output': 'annotated_photos_keywords_full.csv'
    }
}

# Current dataset
IMAGES_DIR = 'test_images'
current_dataset = 'random_200'  # Default dataset
CSV_PATH = DATASETS[current_dataset]['source']
OUTPUT_CSV_PATH = DATASETS[current_dataset]['output']

# Load CSV data - prioritize annotated results if they exist
if os.path.exists(OUTPUT_CSV_PATH):
    print(f"Loading existing annotations from {OUTPUT_CSV_PATH}")
    df = pd.read_csv(OUTPUT_CSV_PATH)
else:
    print(f"Loading fresh data from {CSV_PATH}")
    df = pd.read_csv(CSV_PATH)

# Auto-save tracking
last_save_time = time.time()
save_needed = False
AUTOSAVE_INTERVAL = 30  # Save every 30 seconds if changes were made

def auto_save_worker():
    """Background thread that periodically saves if changes were made"""
    global last_save_time, save_needed
    while True:
        time.sleep(10)  # Check every 10 seconds
        if save_needed and (time.time() - last_save_time) >= AUTOSAVE_INTERVAL:
            try:
                df.to_csv(OUTPUT_CSV_PATH, index=False)
                last_save_time = time.time()
                save_needed = False
                print(f"[Auto-save] Saved at {time.strftime('%H:%M:%S')}")
            except Exception as e:
                print(f"[Auto-save] Error: {e}")

# Start background auto-save thread
auto_save_thread = threading.Thread(target=auto_save_worker, daemon=True)
auto_save_thread.start()

# Score columns (endings in '_score')
SCORE_CATEGORIES = [
    'structuralintegrity',
    'firesafety',
    'electricalsafety',
    'sliptripfallrisk',
    'foodsafetyhygiene',
    'equipmentmaintenance',
    'overallcleanliness'
]

# Initialize human annotation columns if they don't exist
for cat in SCORE_CATEGORIES:
    human_score_col = f'{cat}_human_score'
    human_explanation_col = f'{cat}_human_explanation'
    if human_score_col not in df.columns:
        df[human_score_col] = None
    if human_explanation_col not in df.columns:
        df[human_explanation_col] = ''

@app.route('/')
def index():
    response = make_response(render_template('index.html'))
    response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    return response

@app.route('/api/datasets', methods=['GET'])
def get_datasets():
    """Return list of available datasets"""
    datasets_info = []
    for key, info in DATASETS.items():
        # Check if annotated version exists and count annotations
        annotated_count = 0
        total_count = 0
        if os.path.exists(info['output']):
            temp_df = pd.read_csv(info['output'])
            total_count = len(temp_df)
            human_cols = [col for col in temp_df.columns if 'human_score' in col]
            if human_cols:
                annotated_count = temp_df[human_cols].notna().any(axis=1).sum()
        elif os.path.exists(info['source']):
            temp_df = pd.read_csv(info['source'])
            total_count = len(temp_df)
        
        datasets_info.append({
            'id': key,
            'name': info['name'],
            'total': int(total_count),  # Convert to Python int
            'annotated': int(annotated_count),  # Convert to Python int
            'active': key == current_dataset
        })
    
    response = jsonify({'datasets': datasets_info})
    response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    return response

@app.route('/api/dataset/switch', methods=['POST'])
def switch_dataset():
    """Switch to a different dataset"""
    global df, CSV_PATH, OUTPUT_CSV_PATH, current_dataset, save_needed
    
    data = request.json
    dataset_id = data.get('dataset_id')
    
    if dataset_id not in DATASETS:
        return jsonify({'error': 'Invalid dataset ID'}), 400
    
    # Save current dataset before switching
    if save_needed:
        df.to_csv(OUTPUT_CSV_PATH, index=False)
        save_needed = False
    
    # Switch to new dataset
    current_dataset = dataset_id
    CSV_PATH = DATASETS[dataset_id]['source']
    OUTPUT_CSV_PATH = DATASETS[dataset_id]['output']
    
    # Load new dataset
    if os.path.exists(OUTPUT_CSV_PATH):
        print(f"Switching to {dataset_id}: Loading annotations from {OUTPUT_CSV_PATH}")
        df = pd.read_csv(OUTPUT_CSV_PATH)
    else:
        print(f"Switching to {dataset_id}: Loading fresh data from {CSV_PATH}")
        df = pd.read_csv(CSV_PATH)
    
    # Initialize human annotation columns if they don't exist
    for cat in SCORE_CATEGORIES:
        human_score_col = f'{cat}_human_score'
        human_explanation_col = f'{cat}_human_explanation'
        if human_score_col not in df.columns:
            df[human_score_col] = None
        if human_explanation_col not in df.columns:
            df[human_explanation_col] = ''
    
    return jsonify({
        'status': 'success',
        'dataset': dataset_id,
        'name': DATASETS[dataset_id]['name'],
        'image_count': len(df)
    })

@app.route('/api/images')
def get_images():
    """Return simplified list of images (lightweight for initial load)"""
    images_data = []
    
    for idx, row in df.iterrows():
        photo_id = row['photo_id']
        image_path = f"{photo_id}.jpg"
        
        # Check if image exists
        if os.path.exists(os.path.join(IMAGES_DIR, image_path)):
            # Only send essential data - load full details on demand
            images_data.append({
                'index': idx,
                'photo_id': photo_id,
                'image_path': image_path,
                'comment': row['comment'] if pd.notna(row['comment']) else '',
                'url': row['url'] if pd.notna(row['url']) else ''
            })
    
    response = jsonify({'images': images_data, 'count': len(images_data)})
    response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    return response

@app.route('/api/image/<int:index>')
def get_image_details(index):
    """Get full details for a specific image including scores"""
    if index < 0 or index >= len(df):
        return jsonify({'error': 'Invalid index'}), 404
    
    row = df.iloc[index]
    scores = {}
    for cat in SCORE_CATEGORIES:
        # Helper function to safely convert to int
        def safe_int(val):
            if pd.notna(val) and str(val).strip() != '':
                try:
                    return int(val)
                except (ValueError, TypeError):
                    return ''
            return ''
        
        scores[cat] = {
            'score': safe_int(row[f'{cat}_score']),
            'explanation': str(row[f'{cat}_explanation']) if pd.notna(row[f'{cat}_explanation']) else '',
            'human_score': safe_int(row[f'{cat}_human_score']),
            'human_explanation': str(row[f'{cat}_human_explanation']) if pd.notna(row[f'{cat}_human_explanation']) else ''
        }
    
    return jsonify({'scores': scores})

@app.route('/api/save', methods=['POST'])
def save_annotation():
    """Save human annotations for a single image"""
    global save_needed
    data = request.json
    idx = data['index']
    annotations = data['annotations']
    
    # Update dataframe
    for cat in SCORE_CATEGORIES:
        if cat in annotations:
            df.at[idx, f'{cat}_human_score'] = annotations[cat].get('human_score', '')
            df.at[idx, f'{cat}_human_explanation'] = annotations[cat].get('human_explanation', '')
    
    # Mark that changes need to be saved (will happen in background thread)
    save_needed = True
    
    return jsonify({'status': 'success'})

@app.route('/api/export', methods=['GET'])
def export_csv():
    """Export annotated data to CSV"""
    global save_needed, last_save_time
    df.to_csv(OUTPUT_CSV_PATH, index=False)
    save_needed = False  # Clear the save flag since we just saved
    last_save_time = time.time()
    return jsonify({'status': 'success', 'filename': OUTPUT_CSV_PATH})

@app.route('/images/<path:filename>')
def serve_image(filename):
    """Serve images from test_images directory"""
    return send_from_directory(IMAGES_DIR, filename)

if __name__ == '__main__':
    # Use debug=False and use_reloader=False for more stable background operation
    app.run(debug=False, port=5001, host='0.0.0.0', use_reloader=False)
