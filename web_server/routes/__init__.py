from flask import Flask
from .download_routes import download_bp
from .html_routes import html_bp
from .process_routes import process_bp
from .visit_route import Visit_bp

def register(app: Flask):
    app.register_blueprint(download_bp)
    app.register_blueprint(html_bp)
    app.register_blueprint(process_bp)
    app.register_blueprint(Visit_bp)
    return app
