#!/usr/bin/env python
"""
Main entry point for the enhanced text classification training.
This script provides a simple interface to run the complete training pipeline.
"""
import os
import sys


def check_dependencies():
    """Check if required dependencies are installed."""
    required = ['sklearn', 'numpy']
    missing = []

    for pkg in required:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)

    if missing:
        print("Error: Missing required dependencies:")
        print(f"  {', '.join(missing)}")
        print("\nPlease install them with:")
        print("  pip install -r requirements.txt")
        return False
    return True


def check_data():
    """Check if data directory exists and has samples."""
    data_dir = "data"
    if not os.path.exists(data_dir):
        print(f"Warning: Data directory '{data_dir}' not found.")
        print("You need to download training data first.")
        print("\nTo download sample data from Wikipedia, run:")
        print("  python lib/data.py --out data --samples 50 --file iso-639-1.csv")
        return False

    # Check for language subdirectories
    lang_dirs = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
    if not lang_dirs:
        print(f"Warning: No language subdirectories found in '{data_dir}'.")
        print("Please download data first.")
        return False

    print(f"Found data for {len(lang_dirs)} languages: {', '.join(sorted(lang_dirs))}")
    return True


def show_usage():
    """Show usage information."""
    print("=" * 60)
    print("TEXT CLASSIFICATION - MINI TRAINING PROJECT")
    print("=" * 60)
    print("\nUsage:")
    print("  python run_training.py [OPTIONS]")
    print("\nOptions:")
    print("  --quick           Quick training with default settings")
    print("  --custom          Use custom settings (interactive)")
    print("  --help            Show this help message")
    print("\nExamples:")
    print("  python run_training.py --quick")
    print("  python run_training.py")
    print("\nAdvanced:")
    print("  python -m lib.train_enhanced --help")
    print("  python -m lib.train_enhanced --test_size 0.3 --classifier_type ComplementNB")
    print("=" * 60)


def quick_training():
    """Run quick training with default settings."""
    print("Starting quick training with default settings...")
    print("=" * 60)

    from lib.train_enhanced import train
    from lib.config import get_default_config

    config = get_default_config()
    train(config)


def interactive_config():
    """Interactive configuration setup."""
    print("=" * 60)
    print("CUSTOM TRAINING SETUP")
    print("=" * 60)

    from lib.config import Config

    config = Config()

    # Ask user for custom settings
    print("\nConfigure training parameters (press Enter for defaults):")

    try:
        # Test size
        test_size_str = input(f"Test set ratio (default: {config.training.test_size}): ")
        if test_size_str:
            config.training.test_size = float(test_size_str)

        # Random state
        random_state_str = input(f"Random state (default: {config.training.random_state}): ")
        if random_state_str:
            config.training.random_state = int(random_state_str)

        # CV folds
        cv_folds_str = input(f"Cross-validation folds (default: {config.training.cv_folds}): ")
        if cv_folds_str:
            config.training.cv_folds = int(cv_folds_str)

        # Classifier type
        print("\nClassifier types:")
        print("  1. MultinomialNB (default)")
        print("  2. ComplementNB")
        classifier_choice = input("Select classifier (1-2, default: 1): ")
        if classifier_choice == "2":
            config.classifier.type = "ComplementNB"

        # Alpha
        alpha_str = input(f"Smoothing alpha (default: {config.classifier.alpha}): ")
        if alpha_str:
            config.classifier.alpha = float(alpha_str)

        print("\nConfiguration:")
        print(f"  Test size: {config.training.test_size}")
        print(f"  Random state: {config.training.random_state}")
        print(f"  CV folds: {config.training.cv_folds}")
        print(f"  Classifier: {config.classifier.type}")
        print(f"  Alpha: {config.classifier.alpha}")

        confirm = input("\nStart training with this configuration? (Y/n): ")
        if confirm.lower() in ['n', 'no']:
            print("Training cancelled.")
            return

    except KeyboardInterrupt:
        print("\n\nConfiguration cancelled.")
        return
    except ValueError as e:
        print(f"\nInvalid input: {e}")
        return

    # Start training
    from lib.train_enhanced import train
    train(config)


def main():
    """Main function."""
    # Check if help is requested
    if len(sys.argv) > 1 and sys.argv[1] in ['-h', '--help', 'help']:
        show_usage()
        return

    # Check dependencies
    if not check_dependencies():
        sys.exit(1)

    # Show welcome message
    print("=" * 60)
    print("TEXT CLASSIFICATION - MINI TRAINING PROJECT")
    print("=" * 60)

    # Check data
    data_ok = check_data()

    # Determine mode
    if len(sys.argv) > 1:
        if sys.argv[1] == '--quick':
            if not data_ok:
                sys.exit(1)
            quick_training()
        elif sys.argv[1] == '--custom':
            if not data_ok:
                sys.exit(1)
            interactive_config()
        else:
            print(f"Unknown option: {sys.argv[1]}")
            show_usage()
    else:
        # Interactive menu
        print("\nWhat would you like to do?")
        print("  1. Quick training (default settings)")
        print("  2. Custom training (configure parameters)")
        print("  3. Show help")
        print("  4. Exit")

        try:
            choice = input("\nEnter choice (1-4, default: 1): ").strip() or '1'

            if choice == '1':
                if not data_ok:
                    sys.exit(1)
                quick_training()
            elif choice == '2':
                if not data_ok:
                    sys.exit(1)
                interactive_config()
            elif choice == '3':
                show_usage()
            elif choice == '4':
                print("Goodbye!")
            else:
                print("Invalid choice.")
        except KeyboardInterrupt:
            print("\n\nGoodbye!")


if __name__ == "__main__":
    main()
