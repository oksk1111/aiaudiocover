from flask import Flask, render_template, request, jsonify, send_file
import os
import shutil
from pathlib import Path
from voice_model import VoiceCloner

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'outputs'
app.config['MODEL_FOLDER'] = 'models'
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max file size

# Initialize voice cloner
voice_cloner = VoiceCloner(model_dir=app.config['MODEL_FOLDER'])

# Ensure directories exist
for folder in [app.config['UPLOAD_FOLDER'], app.config['OUTPUT_FOLDER'], app.config['MODEL_FOLDER']]:
    os.makedirs(folder, exist_ok=True)

@app.route('/')
def index():
    """Main page with voice training and conversion interface"""
    return render_template('index.html')

@app.route('/upload_training_data', methods=['POST'])
def upload_training_data():
    """Upload voice samples for training"""
    try:
        if 'files' not in request.files:
            return jsonify({'error': 'No files provided'}), 400
        
        files = request.files.getlist('files')
        if not files or files[0].filename == '':
            return jsonify({'error': 'No files selected'}), 400
        
        # Create user-specific training directory
        user_id = request.form.get('user_id', 'default_user')
        user_dir = os.path.join(app.config['UPLOAD_FOLDER'], user_id, 'training')
        os.makedirs(user_dir, exist_ok=True)
        
        saved_files = []
        for file in files:
            if file and allowed_audio_file(file.filename):
                filename = secure_filename(file.filename)
                filepath = os.path.join(user_dir, filename)
                file.save(filepath)
                saved_files.append(filename)
        
        return jsonify({
            'success': True,
            'message': f'{len(saved_files)} files uploaded successfully',
            'files': saved_files,
            'user_id': user_id
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/train_model', methods=['POST'])
def train_model():
    """Train voice cloning model with uploaded samples"""
    try:
        data = request.get_json()
        user_id = data.get('user_id', 'default_user')
        model_name = data.get('model_name', f'{user_id}_model')
        
        training_dir = os.path.join(app.config['UPLOAD_FOLDER'], user_id, 'training')
        
        if not os.path.exists(training_dir) or not os.listdir(training_dir):
            return jsonify({'error': 'No training data found'}), 400
        
        # Start training process
        success, message = voice_cloner.train_model(
            training_dir=training_dir,
            model_name=model_name,
            user_id=user_id
        )
        
        if success:
            return jsonify({
                'success': True,
                'message': message,
                'model_name': model_name
            })
        else:
            return jsonify({'error': message}), 500
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/upload_source_audio', methods=['POST'])
def upload_source_audio():
    """Upload source audio file for voice conversion"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if file and allowed_audio_file(file.filename):
            user_id = request.form.get('user_id', 'default_user')
            filename = secure_filename(file.filename)
            
            source_dir = os.path.join(app.config['UPLOAD_FOLDER'], user_id, 'source')
            os.makedirs(source_dir, exist_ok=True)
            
            filepath = os.path.join(source_dir, filename)
            file.save(filepath)
            
            return jsonify({
                'success': True,
                'message': 'Source audio uploaded successfully',
                'filename': filename
            })
        
        return jsonify({'error': 'Invalid file type'}), 400
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/convert_voice', methods=['POST'])
def convert_voice():
    """Convert source audio using trained voice model"""
    try:
        data = request.get_json()
        user_id = data.get('user_id', 'default_user')
        source_filename = data.get('source_filename')
        model_name = data.get('model_name', f'{user_id}_model')
        
        if not source_filename:
            return jsonify({'error': 'No source file specified'}), 400
        
        source_path = os.path.join(app.config['UPLOAD_FOLDER'], user_id, 'source', source_filename)
        
        if not os.path.exists(source_path):
            return jsonify({'error': 'Source file not found'}), 404
        
        # Perform voice conversion
        output_filename = f'converted_{source_filename}'
        output_path = os.path.join(app.config['OUTPUT_FOLDER'], user_id, output_filename)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        success, message = voice_cloner.convert_voice(
            source_audio=source_path,
            output_path=output_path,
            model_name=model_name,
            user_id=user_id
        )
        
        if success:
            return jsonify({
                'success': True,
                'message': message,
                'output_filename': output_filename
            })
        else:
            return jsonify({'error': message}), 500
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/download/<user_id>/<filename>')
def download_file(user_id, filename):
    """Download converted audio file"""
    try:
        file_path = os.path.join(app.config['OUTPUT_FOLDER'], user_id, filename)
        if os.path.exists(file_path):
            return send_file(file_path, as_attachment=True)
        return jsonify({'error': 'File not found'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/list_models/<user_id>')
def list_models(user_id):
    """List available trained models for a user"""
    try:
        models = voice_cloner.list_user_models(user_id)
        return jsonify({
            'success': True,
            'models': models
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

def allowed_audio_file(filename):
    """Check if file extension is allowed"""
    ALLOWED_EXTENSIONS = {'wav', 'mp3', 'flac', 'ogg', 'm4a', 'aac'}
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def secure_filename(filename):
    """Secure filename by removing unsafe characters"""
    import re
    filename = re.sub(r'[^\w\s.-]', '', filename)
    return filename.strip()

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
