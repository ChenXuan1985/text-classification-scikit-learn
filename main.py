"""
Main entry point for enhanced text classification training.
Provides a complete training pipeline with configuration options.
"""

import argparse
import sys
import os

# Add lib to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lib.config import (
    ProjectConfig, 
    VectorizerConfig, 
    ClassifierConfig, 
    TrainingConfig,
    OutputConfig,
    get_default_config,
    get_fast_config,
    get_high_accuracy_config
)
from lib.train_enhanced import run_training


def create_config_from_args(args) -> ProjectConfig:
    """Create configuration from command line arguments."""
    
    # Use preset config if specified
    if args.preset == 'fast':
        config = get_fast_config()
    elif args.preset == 'accurate':
        config = get_high_accuracy_config()
    else:
        config = get_default_config()
    
    # Override with command line arguments
    if args.data_dir:
        config.data_dir = args.data_dir
    if args.output_dir:
        config.output.output_dir = args.output_dir
    if args.vectorizer:
        config.vectorizer.vectorizer_type = args.vectorizer
    if args.classifier:
        config.classifier.classifier_type = args.classifier
    if args.test_size is not None:
        config.training.test_size = args.test_size
    if args.random_state is not None:
        config.training.random_state = args.random_state
    if args.cv_folds:
        config.training.cv_folds = args.cv_folds
    if args.ngram_min and args.ngram_max:
        config.vectorizer.ngram_range = (args.ngram_min, args.ngram_max)
    if args.max_features:
        config.vectorizer.max_features = args.max_features
    
    return config


def main():
    parser = argparse.ArgumentParser(
        description='Enhanced Text Classification Training',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Default training
  python main.py
  
  # Fast training for quick testing
  python main.py --preset fast
  
  # High accuracy training
  python main.py --preset accurate
  
  # Custom configuration
  python main.py --data-dir data --classifier logistic_regression --cv-folds 10
  
  # Load config from file
  python main.py --config my_config.json
        """
    )
    
    # Configuration source
    parser.add_argument('--config', type=str,
                        help='Load configuration from JSON file')
    parser.add_argument('--preset', type=str, 
                        choices=['default', 'fast', 'accurate'],
                        default='default',
                        help='Use preset configuration')
    
    # Data settings
    parser.add_argument('--data-dir', type=str,
                        help='Directory containing training data')
    parser.add_argument('--output-dir', type=str,
                        help='Directory for output files')
    
    # Vectorizer settings
    parser.add_argument('--vectorizer', type=str,
                        choices=['tfidf', 'count'],
                        help='Vectorizer type')
    parser.add_argument('--ngram-min', type=int,
                        help='Minimum n-gram range')
    parser.add_argument('--ngram-max', type=int,
                        help='Maximum n-gram range')
    parser.add_argument('--max-features', type=int,
                        help='Maximum number of features')
    
    # Classifier settings
    parser.add_argument('--classifier', type=str,
                        choices=['multinomial_nb', 'complement_nb', 
                                'logistic_regression', 'linear_svc'],
                        help='Classifier type')
    
    # Training settings
    parser.add_argument('--test-size', type=float,
                        help='Test set proportion (0.0-1.0)')
    parser.add_argument('--random-state', type=int,
                        help='Random seed for reproducibility')
    parser.add_argument('--cv-folds', type=int,
                        help='Number of cross-validation folds')
    
    # Other options
    parser.add_argument('--save-config', action='store_true',
                        help='Save configuration to output directory')
    parser.add_argument('--list-presets', action='store_true',
                        help='List available presets and exit')
    
    args = parser.parse_args()
    
    # List presets if requested
    if args.list_presets:
        print("Available presets:")
        print("  default  - Balanced configuration")
        print("  fast     - Quick training with reduced features")
        print("  accurate - High accuracy with more features and CV folds")
        return
    
    # Load or create configuration
    if args.config:
        print(f"Loading configuration from: {args.config}")
        config = ProjectConfig.load(args.config)
    else:
        config = create_config_from_args(args)
    
    # Print configuration
    print("\nConfiguration:")
    print(f"  Data directory: {config.data_dir}")
    print(f"  Output directory: {config.output.output_dir}")
    print(f"  Vectorizer: {config.vectorizer.vectorizer_type}")
    print(f"  N-gram range: {config.vectorizer.ngram_range}")
    print(f"  Classifier: {config.classifier.classifier_type}")
    print(f"  Test size: {config.training.test_size}")
    print(f"  CV folds: {config.training.cv_folds}")
    print(f"  Random state: {config.training.random_state}")
    
    # Check data directory exists
    if not os.path.exists(config.data_dir):
        print(f"\nError: Data directory not found: {config.data_dir}")
        print("Please run data download first:")
        print(f"  python lib/data.py --out {config.data_dir} --samples 100 --file iso-639-1.csv")
        sys.exit(1)
    
    # Run training
    try:
        model, results = run_training(config)
        
        # Save config if requested
        if args.save_config:
            config_path = os.path.join(config.output.output_dir, 'used_config.json')
            config.save(config_path)
            print(f"\nConfiguration saved to: {config_path}")
        
        print("\nTraining completed successfully!")
        print(f"Model saved to: {results['saved_files'].get('model', 'N/A')}")
        print(f"Metrics saved to: {results['saved_files'].get('metrics', 'N/A')}")
        
    except Exception as e:
        print(f"\nError during training: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
