import os
import cv2
import uuid
import json
import sqlite3
import pandas as pd
import threading
import time
import queue
from datetime import datetime
from flask import Flask, request, jsonify, render_template, send_file, redirect, url_for, Response, stream_with_context

app = Flask(__name__)
UPLOAD_FOLDER = './static/uploads'
OUTPUT_FOLDER = './static/outputs'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['OUTPUT_FOLDER'] = OUTPUT_FOLDER

engine = None
engine_loading = False
engine_load_time = 0

def background_load_engine():
    global engine, engine_loading, engine_load_time
    engine_loading = True
    print("⏳ [System Initializing] Loading diagnostic pipeline in background...")
    try:
        from pipeline_engine import IntegratedDiagnosticPipeline
        start_time = time.time()
        engine = IntegratedDiagnosticPipeline()
        engine_load_time = time.time() - start_time
        print(f"🚀 [System Ready] Diagnostic pipeline loaded successfully! (took {engine_load_time:.2f}s)")
    except Exception as e:
        print(f"❌ [System Error] Failed to load engine: {e}")
    finally:
        engine_loading = False

def init_engine():
    global engine
    if engine is None:
        if engine_loading:
            while engine_loading:
                time.sleep(0.1)
        else:
            from pipeline_engine import IntegratedDiagnosticPipeline
            engine = IntegratedDiagnosticPipeline()
            print("🚀 [System Ready] Diagnostic pipeline loaded!")
    return engine

threading.Thread(target=background_load_engine, daemon=True).start()

def init_db():
    conn = sqlite3.connect('cases.db')
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS cases (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            uid TEXT UNIQUE,
            filename TEXT,
            dl_prediction TEXT,
            dl_confidences TEXT,
            svm_prediction TEXT,
            svm_confidences TEXT,
            dataset_source TEXT,
            manual_label TEXT,
            upload_time TEXT,
            src_path TEXT,
            dip_enhanced_path TEXT,
            dip_mask_path TEXT,
            dip_roi_path TEXT,
            dl_grid_path TEXT,
            dl_viz_path TEXT,
            hist_raw_path TEXT,
            hist_dip_path TEXT,
            hist_dl_path TEXT
        )
    ''')
    conn.commit()
    conn.close()

init_db()

@app.route('/')
def index():
    return render_template('index.html', page='home', engine_available=engine is not None)

@app.route('/experiment')
def experiment():
    return render_template('experiment.html', page='experiment', engine_available=engine is not None)

@app.route('/cases')
def cases():
    return render_template('cases.html', page='cases', engine_available=engine is not None)

@app.route('/batch')
def batch():
    return render_template('batch.html', page='batch', engine_available=engine is not None)

@app.route('/config')
def config():
    return render_template('config.html', page='config', engine_available=engine is not None)

@app.route('/settings')
def settings():
    return render_template('settings.html', page='settings', engine_available=engine is not None)

@app.route('/process', methods=['POST'])
def process():
    if 'file' not in request.files:
        return jsonify({"error": "No file"}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "Empty file"}), 400
    
    init_engine()
    
    manual_label = request.form.get('manual_label', '')
    dataset_source = request.form.get('dataset_source', 'Kaggle')
    
    try:
        uid = str(uuid.uuid4())
        src_path = f"./static/uploads/{uid}_src.png"
        file.save(src_path)
        
        res = engine.run_full_comparison_pipeline(src_path, uid)
        
        p_dl_grid = res['path_dl_grid']
        p_dl_viz = f"./static/outputs/{uid}_dl_viz.png"
        p_dip_enhanced = f"./static/outputs/{uid}_dip_enhanced.png"
        p_dip_mask = f"./static/outputs/{uid}_dip_mask.png"
        p_dip_roi = f"./static/outputs/{uid}_dip_roi.png"
        p_dip_gauss = f"./static/outputs/{uid}_dip_gauss.png"
        
        cv2.imwrite(p_dl_viz, cv2.cvtColor(res['dl_blended_viz'], cv2.COLOR_RGB2BGR))
        cv2.imwrite(p_dip_enhanced, res['dip_enhanced'])
        cv2.imwrite(p_dip_mask, res['dip_mask'])
        cv2.imwrite(p_dip_roi, res['dip_segmented_roi'])
        cv2.imwrite(p_dip_gauss, res.get('dip_gauss', res['dip_enhanced']))
        
        conn = sqlite3.connect('cases.db')
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO cases (uid, filename, dl_prediction, dl_confidences, 
                              svm_prediction, svm_confidences, dataset_source, 
                              manual_label, upload_time, src_path, dip_enhanced_path, 
                              dip_mask_path, dip_roi_path, dl_grid_path, dl_viz_path,
                              hist_raw_path, hist_dip_path, hist_dl_path)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            uid, file.filename,
            res['dl_prediction'], json.dumps(res['dl_confidences']),
            res['svm_prediction'], json.dumps(res['svm_confidences']),
            dataset_source, manual_label,
            datetime.now().isoformat(),
            src_path, p_dip_enhanced, p_dip_mask, p_dip_roi,
            p_dl_grid, p_dl_viz,
            res['path_hist_raw'], res['path_hist_dip'], res['path_hist_dl']
        ))
        conn.commit()
        conn.close()
        
        return jsonify({
            "uid": uid,
            "dl_prediction": res['dl_prediction'],
            "dl_confidences": res['dl_confidences'],
            "svm_prediction": res['svm_prediction'],
            "svm_confidences": res['svm_confidences'],
            "p_raw_src": src_path,
            "p_dl_grid": p_dl_grid,
            "p_dl_viz": p_dl_viz,
            "p_dip_enhanced": p_dip_enhanced,
            "p_dip_mask": p_dip_mask,
            "p_dip_roi": p_dip_roi,
            "p_dip_gauss": p_dip_gauss,
            "p_hist_raw": res['path_hist_raw'],
            "p_hist_dip": res['path_hist_dip'],
            "p_hist_dl": res['path_hist_dl'],
            "features": res.get('features', {}),
            "saved": True
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/batch_process', methods=['POST'])
def batch_process():
    files = request.files.getlist('files[]')
    
    if not files:
        return jsonify({"error": "No files"}), 400
    
    init_engine()
    
    results = []
    total = len(files)
    
    for file in files:
        if file.filename == '' or not file.filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue
        
        try:
            uid = str(uuid.uuid4())
            src_path = f"./static/uploads/{uid}_src.png"
            
            file_content = file.read()
            with open(src_path, 'wb') as f:
                f.write(file_content)
            
            res = engine.run_full_comparison_pipeline(src_path, uid)
            
            p_dl_viz = f"./static/outputs/{uid}_dl_viz.png"
            p_dip_enhanced = f"./static/outputs/{uid}_dip_enhanced.png"
            p_dip_mask = f"./static/outputs/{uid}_dip_mask.png"
            p_dip_roi = f"./static/outputs/{uid}_dip_roi.png"
            
            cv2.imwrite(p_dl_viz, cv2.cvtColor(res['dl_blended_viz'], cv2.COLOR_RGB2BGR))
            cv2.imwrite(p_dip_enhanced, res['dip_enhanced'])
            cv2.imwrite(p_dip_mask, res['dip_mask'])
            cv2.imwrite(p_dip_roi, res['dip_segmented_roi'])
            
            conn = sqlite3.connect('cases.db')
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO cases (uid, filename, dl_prediction, dl_confidences, 
                                  svm_prediction, svm_confidences, dataset_source, 
                                  manual_label, upload_time, src_path, dip_enhanced_path, 
                                  dip_mask_path, dip_roi_path, dl_grid_path, dl_viz_path,
                                  hist_raw_path, hist_dip_path, hist_dl_path)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                uid, file.filename,
                res['dl_prediction'], json.dumps(res['dl_confidences']),
                res['svm_prediction'], json.dumps(res['svm_confidences']),
                'Batch', '',
                datetime.now().isoformat(),
                src_path, p_dip_enhanced, p_dip_mask, p_dip_roi,
                res['path_dl_grid'], p_dl_viz,
                res['path_hist_raw'], res['path_hist_dip'], res['path_hist_dl']
            ))
            conn.commit()
            conn.close()
            
            results.append({
                "filename": file.filename,
                "uid": uid,
                "dl_prediction": res['dl_prediction'],
                "dl_confidences": res['dl_confidences'],
                "svm_prediction": res['svm_prediction'],
                "svm_confidences": res['svm_confidences'],
                "p_dl_viz": p_dl_viz
            })
            
        except Exception as e:
            results.append({"filename": file.filename, "error": str(e)})
    
    return jsonify({"results": results, "total": total})

@app.route('/get_cases', methods=['GET'])
def get_cases():
    page = int(request.args.get('page', 1))
    per_page = 10
    offset = (page - 1) * per_page
    
    filters = {}
    if request.args.get('dl_prediction'):
        filters['dl_prediction'] = request.args.get('dl_prediction')
    if request.args.get('svm_prediction'):
        filters['svm_prediction'] = request.args.get('svm_prediction')
    if request.args.get('dataset_source'):
        filters['dataset_source'] = request.args.get('dataset_source')
    if request.args.get('search'):
        filters['search'] = request.args.get('search')
    
    conn = sqlite3.connect('cases.db')
    cursor = conn.cursor()
    
    query = 'SELECT * FROM cases'
    params = []
    conditions = []
    
    if filters:
        if 'dl_prediction' in filters:
            conditions.append('dl_prediction = ?')
            params.append(filters['dl_prediction'])
        if 'svm_prediction' in filters:
            conditions.append('svm_prediction = ?')
            params.append(filters['svm_prediction'])
        if 'dataset_source' in filters:
            conditions.append('dataset_source = ?')
            params.append(filters['dataset_source'])
        if 'search' in filters:
            conditions.append('filename LIKE ?')
            params.append(f'%{filters["search"]}%')
        query += ' WHERE ' + ' AND '.join(conditions)
    
    query += ' ORDER BY upload_time DESC LIMIT ? OFFSET ?'
    params.extend([per_page, offset])
    
    cursor.execute(query, params)
    cases = cursor.fetchall()
    
    cursor.execute('SELECT COUNT(*) FROM cases' + (' WHERE ' + ' AND '.join(conditions) if conditions else ''), params[:-2])
    total = cursor.fetchone()[0]
    
    conn.close()
    
    case_list = []
    for case in cases:
        case_list.append({
            'id': case[0],
            'uid': case[1],
            'filename': case[2],
            'dl_prediction': case[3],
            'dl_confidences': json.loads(case[4]),
            'svm_prediction': case[5],
            'svm_confidences': json.loads(case[6]),
            'dataset_source': case[7],
            'manual_label': case[8],
            'upload_time': case[9],
            'src_path': case[10],
            'dip_enhanced_path': case[11],
            'dip_mask_path': case[12],
            'dip_roi_path': case[13],
            'dl_grid_path': case[14],
            'dl_viz_path': case[15],
            'hist_raw_path': case[16],
            'hist_dip_path': case[17],
            'hist_dl_path': case[18]
        })
    
    return jsonify({
        'cases': case_list,
        'total': total,
        'page': page,
        'total_pages': (total + per_page - 1) // per_page
    })

@app.route('/get_case/<uid>', methods=['GET'])
def get_case(uid):
    conn = sqlite3.connect('cases.db')
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM cases WHERE uid = ?', (uid,))
    case = cursor.fetchone()
    conn.close()
    
    if case:
        return jsonify({
            'id': case[0],
            'uid': case[1],
            'filename': case[2],
            'dl_prediction': case[3],
            'dl_confidences': json.loads(case[4]),
            'svm_prediction': case[5],
            'svm_confidences': json.loads(case[6]),
            'dataset_source': case[7],
            'manual_label': case[8],
            'upload_time': case[9],
            'src_path': case[10],
            'dip_enhanced_path': case[11],
            'dip_mask_path': case[12],
            'dip_roi_path': case[13],
            'dl_grid_path': case[14],
            'dl_viz_path': case[15],
            'hist_raw_path': case[16],
            'hist_dip_path': case[17],
            'hist_dl_path': case[18]
        })
    return jsonify({"error": "Case not found"}), 404

@app.route('/delete_case/<uid>', methods=['DELETE'])
def delete_case(uid):
    conn = sqlite3.connect('cases.db')
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM cases WHERE uid = ?', (uid,))
    case = cursor.fetchone()
    
    if case:
        paths_to_delete = [
            case[10], case[11], case[12], case[13],
            case[14], case[15], case[16], case[17], case[18]
        ]
        for path in paths_to_delete:
            if path and os.path.exists(path):
                os.remove(path)
        
        cursor.execute('DELETE FROM cases WHERE uid = ?', (uid,))
        conn.commit()
        conn.close()
        return jsonify({"success": True})
    conn.close()
    return jsonify({"error": "Case not found"}), 404

@app.route('/export_pdf', methods=['POST'])
def export_pdf():
    data = request.get_json()
    uids = data.get('uids', [])
    
    if not uids:
        return jsonify({"error": "No cases selected"}), 400
    
    conn = sqlite3.connect('cases.db')
    placeholders = ','.join('?' * len(uids))
    query = f'SELECT * FROM cases WHERE uid IN ({placeholders})'
    df = pd.read_sql_query(query, conn, params=uids)
    conn.close()
    
    if df.empty:
        return jsonify({"error": "No cases found"}), 400
    
    os.makedirs('./static/outputs', exist_ok=True)
    
    try:
        from fpdf import FPDF
        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()
        
        pdf.set_font('Arial', 'B', 16)
        pdf.cell(0, 10, 'Pneumonia Diagnosis Report', ln=True, align='C')
        pdf.set_font('Arial', '', 10)
        pdf.cell(0, 8, f'Time: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}', ln=True, align='C')
        pdf.ln(10)
        
        for _, row in df.iterrows():
            pdf.set_font('Arial', 'B', 12)
            pdf.cell(0, 8, f'Case: {row["filename"]}', ln=True)
            pdf.set_font('Arial', '', 10)
            
            dl_conf = json.loads(row['dl_confidences'])
            svm_conf = json.loads(row['svm_confidences'])
            
            pdf.cell(40, 6, f'DL: {row["dl_prediction"]}')
            pdf.cell(0, 6, f'Conf: {(dl_conf[row["dl_prediction"]]*100):.1f}%', ln=True)
            pdf.cell(40, 6, f'SVM: {row["svm_prediction"]}')
            pdf.cell(0, 6, f'Conf: {(svm_conf[row["svm_prediction"]]*100):.1f}%', ln=True)
            pdf.cell(40, 6, f'Source: {row["dataset_source"]}')
            pdf.cell(0, 6, f'Time: {row["upload_time"]}', ln=True)
            pdf.ln(5)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = f'./static/outputs/report_{timestamp}.pdf'
        pdf.output(output_path)
        return jsonify({"path": '/' + output_path.replace('./', '')})
    except Exception as e:
        return jsonify({"error": f"PDF export failed: {str(e)}"}), 500

@app.route('/export_excel', methods=['POST'])
def export_excel():
    data = request.get_json()
    uids = data.get('uids', [])
    
    if not uids:
        return jsonify({"error": "No cases selected"}), 400
    
    conn = sqlite3.connect('cases.db')
    if len(uids) == 1:
        query = 'SELECT * FROM cases WHERE uid = ?'
        df = pd.read_sql_query(query, conn, params=uids)
    else:
        placeholders = ','.join('?' * len(uids))
        query = f'SELECT * FROM cases WHERE uid IN ({placeholders})'
        df = pd.read_sql_query(query, conn, params=uids)
    conn.close()
    
    if df.empty:
        return jsonify({"error": "No cases found"}), 400
    
    # Parse confidences
    df['dl_normal'] = df['dl_confidences'].apply(lambda x: json.loads(x).get('NORMAL', 0))
    df['dl_bacterial'] = df['dl_confidences'].apply(lambda x: json.loads(x).get('BACTERIAL', 0))
    df['dl_viral'] = df['dl_confidences'].apply(lambda x: json.loads(x).get('VIRAL', 0))
    df['svm_normal'] = df['svm_confidences'].apply(lambda x: json.loads(x).get('NORMAL', 0))
    df['svm_bacterial'] = df['svm_confidences'].apply(lambda x: json.loads(x).get('BACTERIAL', 0))
    df['svm_viral'] = df['svm_confidences'].apply(lambda x: json.loads(x).get('VIRAL', 0))
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs('./static/outputs', exist_ok=True)
    
    # Use CSV — universally compatible, no library needed
    csv_path = f'./static/outputs/export_{timestamp}.csv'
    cols = ['uid', 'filename', 'dl_prediction', 'svm_prediction',
            'dl_normal', 'dl_bacterial', 'dl_viral',
            'svm_normal', 'svm_bacterial', 'svm_viral',
            'dataset_source', 'manual_label', 'upload_time']
    df.to_csv(csv_path, index=False, encoding='utf-8-sig', columns=cols)
    
    return jsonify({"path": '/' + csv_path.replace('./', '')})

@app.route('/custom_preprocess', methods=['POST'])
def custom_preprocess():
    if 'file' not in request.files:
        return jsonify({"error": "No file"}), 400
    
    file = request.files['file']
    try:
        gauss_k = int(request.form.get('gauss_k', 5))
        clip_limit = float(request.form.get('clip_limit', 2.0))
    except (ValueError, TypeError):
        gauss_k, clip_limit = 5, 2.0
    
    try:
        uid = str(uuid.uuid4())
        src_path = f"./static/uploads/{uid}_src.png"
        
        file_content = file.read()
        with open(src_path, 'wb') as f:
            f.write(file_content)
        
        raw = cv2.imread(src_path, cv2.IMREAD_GRAYSCALE)
        if raw is None:
            return jsonify({"error": "Cannot read image"}), 400
        
        p_gauss = f"./static/outputs/{uid}_gauss.png"
        if gauss_k > 0 and gauss_k % 2 == 0:
            gauss_k += 1
        if gauss_k > 0:
            blur = cv2.GaussianBlur(raw, (gauss_k, gauss_k), 1.5)
        else:
            blur = raw
        cv2.imwrite(p_gauss, blur)
        
        p_clahe = f"./static/outputs/{uid}_clahe.png"
        if clip_limit > 0:
            clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
            enhanced = clahe.apply(blur)
        else:
            enhanced = blur
        cv2.imwrite(p_clahe, enhanced)
        
        p_otsu = f"./static/outputs/{uid}_otsu.png"
        _, otsu_bin = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        cv2.imwrite(p_otsu, otsu_bin)
        
        return jsonify({
            "p_raw": '/' + src_path.replace('./', ''),
            "p_gauss": '/' + p_gauss.replace('./', ''),
            "p_clahe": '/' + p_clahe.replace('./', ''),
            "p_otsu": '/' + p_otsu.replace('./', ''),
            "p_dl_viz": '/' + p_clahe.replace('./', '')
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/dl_static/<filename>')
def get_dl_academic_assets(filename):
    target_path = os.path.join("./logs/viz_gallery",
                               filename.replace("3_tsne.png", "3_deep_feature_extraction_tsne.png").replace(
                                   "4_matrix.png", "4_deep_classification_matrix.png"))
    if os.path.exists(target_path):
        return send_file(target_path, mimetype='image/png')
    return "Not Found", 404

@app.route('/clear_cache')
def clear_cache():
    for folder in [UPLOAD_FOLDER, OUTPUT_FOLDER]:
        for f in os.listdir(folder):
            if f.endswith('.png'):
                os.remove(os.path.join(folder, f))
    
    conn = sqlite3.connect('cases.db')
    cursor = conn.cursor()
    cursor.execute('DELETE FROM cases')
    conn.commit()
    conn.close()
    
    return jsonify({"success": True})

@app.route('/health')
def health_check():
    import sqlite3
    status = {
        "app": "running",
        "engine": "loading" if engine_loading else ("ready" if engine is not None else "not loaded"),
        "cv2": True,
        "fpdf": False,
        "db": False,
        "static_uploads": os.path.isdir('./static/uploads'),
        "static_outputs": os.path.isdir('./static/outputs'),
        "logs_viz": os.path.isdir('./logs/viz_gallery')
    }
    try:
        from fpdf import FPDF; status["fpdf"] = True
    except ImportError:
        pass
    try:
        conn = sqlite3.connect('cases.db')
        conn.execute('SELECT COUNT(*) FROM cases').fetchone()
        conn.close()
        status["db"] = True
    except Exception:
        pass
    return jsonify(status)

if __name__ == '__main__':
    init_engine()
    app.run(host='0.0.0.0', port=5000, debug=False)
