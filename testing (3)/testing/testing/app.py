import atexit

from flask import Flask, render_template, request, jsonify, Response, redirect, url_for
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
import cv2
import time
from camera import get_camera, release_camera

app = Flask(__name__)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///helmet_system.db'
app.config['SECRET_KEY'] = 'helmet-detection-secure-key-2024'

db = SQLAlchemy(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# ================= USER MODEL =================
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password = db.Column(db.String(255), nullable=False)

    def set_password(self, password):
        self.password = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password, password)

@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))

# Create database tables
with app.app_context():
    db.create_all()

# ================= AUTHENTICATION ROUTES =================
@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('index'))
    
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        user = User.query.filter_by(username=username).first()
        
        if user and user.check_password(password):
            login_user(user)
            return redirect(url_for('index'))
        else:
            return render_template('login.html', error='Invalid username or password')
    
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('index'))
    
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')
        
        # Validation
        if not username or not email or not password:
            return render_template('register.html', error='All fields are required')
        
        if password != confirm_password:
            return render_template('register.html', error='Passwords do not match')
        
        if User.query.filter_by(username=username).first():
            return render_template('register.html', error='Username already exists')
        
        if User.query.filter_by(email=email).first():
            return render_template('register.html', error='Email already registered')
        
        # Create new user
        user = User(username=username, email=email)
        user.set_password(password)
        
        db.session.add(user)
        db.session.commit()
        
        return redirect(url_for('login'))
    
    return render_template('register.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

# ================= DASHBOARD ROUTES =================
@app.route('/')
@login_required
def index():
    cam = get_camera()
    if cam and cam.is_ready():
        fines = cam.get_fines() if cam else []
        stats = cam.get_stats() if cam else {'total_fines': 0, 'helmet_detections': 0, 'violations': 0}
    else:
        fines = []
        stats = {'total_fines': 0, 'helmet_detections': 0, 'violations': 0}
    return render_template('index.html', fines=fines, stats=stats, username=current_user.username)

@app.route('/video')
@login_required
def video():
    def generate_frames():
        cam = get_camera()
        if cam is None:
            return
        
        while True:
            frame, _ = cam.get_frame()
            if frame is not None:
                ret, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                if ret:
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            time.sleep(0.02)  # ~50 FPS streaming
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/fines')
@login_required
def fines():
    cam = get_camera()
    if cam:
        return jsonify({
            'fines': cam.get_fines(),
            'stats': cam.get_stats(),
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
        })
    return jsonify({'fines': [], 'stats': {}})

@app.route('/status')
@login_required
def status():
    """Get current detection status"""
    cam = get_camera()
    if cam:
        stats = cam.get_stats()
        return jsonify({
            'is_ready': cam.is_ready(),
            'total_fines': stats['total_fines'],
            'helmet_detections': stats['helmet_detections'],
            'violations': stats['violations'],
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
        })
    return jsonify({'error': 'Camera not available'})

@app.route('/issue_fine', methods=['POST'])
@login_required
def issue_fine():
    cam = get_camera()
    if cam:
        success = cam.issue_manual_fine()
        return jsonify({'success': success, 'message': 'Fine issued' if success else 'Cooldown active'})
    return jsonify({'error': 'Camera not available'})

@app.route('/reset', methods=['POST'])
@login_required
def reset():
    """Reset all fines and statistics"""
    cam = get_camera()
    if cam:
        cam.fines = []
        cam.helmet_detections = 0
        cam.violations = 0
        return jsonify({'success': True, 'message': 'All fines and statistics reset'})
    return jsonify({'error': 'Camera not available'})

if __name__ == '__main__':
    atexit.register(release_camera)
    app.run(debug=True, use_reloader=False)
