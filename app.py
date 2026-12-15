"""Local Killian.ai entry point. Run from the project directory."""
from killian.web.routes import app


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
