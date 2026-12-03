from flask import Flask, render_template
from flask_socketio import SocketIO

from pymelt_gui.jobs.queue import JobQueue
from pymelt_gui.routes.api_batch import bp as api_batch_bp
from pymelt_gui.routes.api_config import bp as api_config_bp
from pymelt_gui.routes.api_export import bp as api_export_bp
from pymelt_gui.routes.api_files import bp as api_files_bp
from pymelt_gui.routes.api_plot import bp as api_plot_bp
from pymelt_gui.routes.api_simulate import bp as api_simulate_bp

socketio = SocketIO(async_mode="threading", cors_allowed_origins="*")


def create_app() -> Flask:
    app = Flask(__name__)
    socketio.init_app(app)

    # Single shared background-job queue. Stored on app.extensions so routes
    # can grab it via current_app without a module-level global.
    app.extensions["pymelt_job_queue"] = JobQueue(socketio)

    app.register_blueprint(api_files_bp)
    app.register_blueprint(api_simulate_bp)
    app.register_blueprint(api_batch_bp)
    app.register_blueprint(api_plot_bp)
    app.register_blueprint(api_export_bp)
    app.register_blueprint(api_config_bp)

    @app.route("/")
    def index():
        return render_template("index.html")

    return app
