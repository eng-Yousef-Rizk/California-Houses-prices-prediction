"""WSGI entry point for production servers (gunicorn, waitress).

    gunicorn --bind 0.0.0.0:5000 wsgi:application
"""
from app import create_app

application = create_app()

if __name__ == "__main__":
    application.run(debug=False)
