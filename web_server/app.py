from flask import Flask
# from werkzeug.utils import secure_filename
from flask_socketio import SocketIO
# from flask_sqlalchemy import SQLAlchemy
# from config import Config

from routes import register
import os


app = Flask(__name__)

# app.config.from_object(Config)

# path_config.init(app)

socketio = SocketIO(app)
register(app)

if __name__ == '__main__':
    socketio.run(app, host='0.0.0.0', debug=True, port=5006)
