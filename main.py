"""
Main entry point for the Flow Matching Electromagnetic Spectrum Reconstruction system.
Supports training, evaluation, and inference with comprehensive command-line interface.
"""
import argparse
import sys
from pathlib import Path
import torch

from config import FullConfig, parse_args, create_config_from_args, save_config
from trainer import SpectrumReconstructionTrainer


def setup_environment(config: FullConfig):
    """Setup CUDA environment and random seeds."""
    # Set CUDA visible devices
    os.environ["CUDA_VISIBLE_DEVICES"] = config.hardware.cuda_visible_devices

    # Set device
    device = torch.device(config.hardware.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Set random seeds for reproducibility
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    # Enable benchmark mode
    if config.hardware.benchmark_mode:
        torch.backends.cudnn.benchmark = True

    # Enable deterministic mode if specified
    if config.hardware.deterministic:
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)


def train_mode(config: FullConfig, args):
    """Run training mode."""
    print("=" * 80)
    print("TRAINING MODE")
    print("=" * 80)

    # Create trainer
    trainer = SpectrumReconstructionTrainer(config)

    # Start training
    trainer.train(resume_from=args.resume_from)

    print("Training completed successfully!")


def evaluate_mode(config: FullConfig, args):
    """Run evaluation mode."""
    print("=" * 80)
    print("EVALUATION MODE")
    print("=" * 80)

    # Create trainer
    trainer = SpectrumReconstructionTrainer(config)

    # Run evaluation
    results = trainer.evaluate(checkpoint_path=args.checkpoint)

    print(f"Evaluation completed with results: {results}")


def inference_mode(config: FullConfig, args):
    """Run inference mode on custom data."""
    print("=" * 80)
    print("INFERENCE MODE")
    print("=" * 80)

    # Load model checkpoint
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    # TODO: Implement inference pipeline
    # This would involve loading the model, processing input data,
    # and generating reconstructions

    print("Inference mode not fully implemented yet.")
    print("Please use the trainer's evaluate method for now.")


def export_mode(config: FullConfig, args):
    """Export model to ONNX or TorchScript."""
    print("=" * 80)
    print("EXPORT MODE")
    print("=" * 80)

    # TODO: Implement model export
    print("Export mode not implemented yet.")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Flow Matching for Electromagnetic Spectrum Reconstruction",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Mode selection
    subparsers = parser.add_subparsers(dest="mode", help="Operation mode")

    # Train mode
    train_parser = subparsers.add_parser("train", help="Train the model")
    train_parser.add_argument("--resume-from", type=str, help="Checkpoint to resume from")

    # Evaluate mode
    eval_parser = subparsers.add_parser("eval", help="Evaluate the model")
    eval_parser.add_argument("--checkpoint", type=str, required=True,
                             help="Checkpoint to evaluate")

    # Inference mode
    infer_parser = subparsers.add_parser("infer", help="Run inference")
    infer_parser.add_argument("--checkpoint", type=str, required=True,
                              help="Checkpoint for inference")
    infer_parser.add_argument("--input-dir", type=str, required=True,
                              help="Directory with input data")
    infer_parser.add_argument("--output-dir", type=str, required=True,
                              help="Directory for output reconstructions")

    # Export mode
    export_parser = subparsers.add_parser("export", help="Export model")
    export_parser.add_argument("--checkpoint", type=str, required=True,
                               help="Checkpoint to export")
    export_parser.add_argument("--format", choices=["onnx", "torchscript"],
                               default="onnx", help="Export format")

    # Parse arguments
    args = parse_args()

    # Create configuration
    config = create_config_from_args(args)

    # Save configuration
    config_path = Path(config.experiment.output_directory) / "config.json"
    save_config(config, config_path)
    print(f"Configuration saved to: {config_path}")

    # Setup environment
    setup_environment(config)

    # Run selected mode
    if args.mode == "train":
        train_mode(config, args)
    elif args.mode == "eval":
        evaluate_mode(config, args)
    elif args.mode == "infer":
        inference_mode(config, args)
    elif args.mode == "export":
        export_mode(config, args)
    else:
        print("Please specify a mode: train, eval, infer, or export")
        sys.exit(1)


if __name__ == "__main__":
    main()