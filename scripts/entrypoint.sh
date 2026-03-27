#!/bin/bash
set -e

COMMAND=${1:-"--help"}

case "$COMMAND" in
    download)
        shift
        python lib/data.py "$@"
        ;;
    train)
        shift
        python lib/train.py "$@"
        ;;
    predict)
        shift
        python lib/predict.py "$@"
        ;;
    test)
        echo "Running smoke test..."
        python -c "from lib.data import download, get_languages_from_file; print('Import test passed')"
        python -c "import sklearn; print(f'sklearn version: {sklearn.__version__}')"
        echo "Smoke test completed successfully!"
        ;;
    --help|-h)
        echo "Usage: entrypoint.sh <command> [options]"
        echo ""
        echo "Commands:"
        echo "  download    Download training data from Wikipedia"
        echo "              Options: --out DIR --samples N --file FILE"
        echo "  train       Train the language classification model"
        echo "              Options: --data DIR"
        echo "  predict     Run prediction with trained model (interactive)"
        echo "  test        Run smoke test"
        echo ""
        echo "Examples:"
        echo "  docker run <image> download --out /app/data --samples 100"
        echo "  docker run -v ./data:/app/data -v ./model.pkl:/app/model.pkl <image> train --data /app/data"
        echo "  docker run -it -v ./model.pkl:/app/model.pkl <image> predict"
        ;;
    *)
        exec "$@"
        ;;
esac
