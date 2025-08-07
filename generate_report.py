"""
Generate evaluation report in Markdown/HTML format
"""

import json
import argparse
from pathlib import Path
from datetime import datetime
import numpy as np

def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Generate evaluation report')
    parser.add_argument('--results-dir', type=str, default='evaluation_results',
                       help='Directory containing evaluation results')
    parser.add_argument('--output', type=str, default='evaluation_report.md',
                       help='Output report file (markdown)')
    parser.add_argument('--format', type=str, default='markdown',
                       choices=['markdown', 'html'],
                       help='Output format')
    return parser.parse_args()


def load_evaluation_results(results_dir):
    """Load all evaluation results from directory"""
    results_dir = Path(results_dir)
    results = {}
    
    # Find all evaluation result files
    for json_file in results_dir.glob('evaluation_results_*.json'):
        with open(json_file, 'r') as f:
            data = json.load(f)
            
        # Extract model name from filename
        model_name = json_file.stem.replace('evaluation_results_', '')
        results[model_name] = data
    
    return results


def load_training_history(logs_dir='logs'):
    """Load training history for all models"""
    logs_dir = Path(logs_dir)
    histories = {}
    
    for json_file in logs_dir.glob('training_history_*.json'):
        with open(json_file, 'r') as f:
            data = json.load(f)
        
        model_name = json_file.stem.replace('training_history_', '')
        histories[model_name] = data
    
    return histories


def generate_markdown_report(results, histories):
    """Generate Markdown report from evaluation results"""
    
    report = []
    report.append("# TOM500 Semantic Segmentation - Evaluation Report")
    report.append(f"\n**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Overview section
    report.append("## Overview\n")
    report.append("Evaluation results for orbital MRI segmentation using the TOM500 dataset.")
    report.append("Dataset contains 9 anatomical structures: SR, LR, MR, IR, ON, FAT, LG, SO, EB.\n")
    
    # Model comparison table
    report.append("## Model Performance Comparison\n")
    report.append("| Model | Mean Dice | Mean IoU | HD95 (mm) | Parameters | Training Time |")
    report.append("|-------|-----------|----------|-----------|------------|---------------|")
    
    for model_name, result in results.items():
        model_info = result.get('model_info', {})
        mean_dice = result.get('mean_dice_no_bg', result.get('mean_dice', 0))
        mean_iou = result.get('mean_iou_no_bg', result.get('mean_iou', 0))
        hd95 = result.get('mean_hausdorff_95', 'N/A')
        num_params = model_info.get('num_parameters', 'N/A')
        
        # Get training time from history if available
        training_time = 'N/A'
        if model_name in histories:
            epochs = histories[model_name].get('model_info', {}).get('epochs_trained', 'N/A')
            training_time = f"{epochs} epochs"
        
        if isinstance(num_params, int):
            num_params = f"{num_params/1e6:.1f}M"
        
        if isinstance(hd95, float):
            hd95 = f"{hd95:.2f}"
        
        report.append(f"| {model_name} | {mean_dice:.4f} | {mean_iou:.4f} | {hd95} | {num_params} | {training_time} |")
    
    report.append("")
    
    # Detailed results for each model
    report.append("## Detailed Results by Model\n")
    
    for model_name, result in results.items():
        report.append(f"### {model_name}\n")
        
        # Model configuration
        model_info = result.get('model_info', {})
        report.append("#### Configuration")
        report.append(f"- **Architecture**: {model_info.get('model_name', 'Unknown')}")
        report.append(f"- **Encoder**: {model_info.get('encoder', 'N/A')}")
        report.append(f"- **Input Size**: {model_info.get('image_size', 256)}×{model_info.get('image_size', 256)}")
        report.append(f"- **Test Time Augmentation**: {model_info.get('use_tta', False)}")
        
        # Training configuration from history
        if model_name in histories:
            train_config = histories[model_name].get('training_config', {})
            report.append("\n#### Training Details")
            report.append(f"- **Batch Size**: {histories[model_name]['model_info'].get('batch_size', 'N/A')}")
            report.append(f"- **Learning Rate**: {histories[model_name]['model_info'].get('learning_rate', 'N/A')}")
            report.append(f"- **Optimizer**: {train_config.get('optimizer', 'N/A')}")
            report.append(f"- **Loss Function**: {histories[model_name]['model_info'].get('loss_function', 'N/A')}")
            report.append(f"- **Early Stopping**: {train_config.get('early_stopping', False)}")
            report.append(f"- **Mixed Precision**: {train_config.get('mixed_precision', False)}")
            
            # Augmentation
            aug_config = train_config.get('augmentation', {})
            if aug_config.get('enabled', False):
                report.append(f"- **Augmentation**: Enabled (Rotation ±{train_config.get('rotation_limit', 15)}°, Flip, Elastic)")
            else:
                report.append("- **Augmentation**: Disabled")
        
        report.append("\n#### Performance Metrics")
        
        # Per-class metrics table
        report.append("\n| Structure | Dice Score | IoU | Precision | Recall |")
        report.append("|-----------|------------|-----|-----------|--------|")
        
        class_names = ['SR', 'LR', 'MR', 'IR', 'ON', 'FAT', 'LG', 'SO', 'EB']
        for class_name in class_names:
            dice = result.get(f'dice_{class_name}', 0)
            iou = result.get(f'iou_{class_name}', 0)
            precision = result.get(f'precision_{class_name}', 0)
            recall = result.get(f'recall_{class_name}', 0)
            report.append(f"| {class_name} | {dice:.4f} | {iou:.4f} | {precision:.4f} | {recall:.4f} |")
        
        # Summary statistics
        report.append("\n#### Summary Statistics")
        report.append(f"- **Mean Dice (all classes)**: {result.get('mean_dice', 0):.4f}")
        report.append(f"- **Mean Dice (no background)**: {result.get('mean_dice_no_bg', 0):.4f}")
        report.append(f"- **Mean IoU (all classes)**: {result.get('mean_iou', 0):.4f}")
        report.append(f"- **Mean IoU (no background)**: {result.get('mean_iou_no_bg', 0):.4f}")
        
        if 'mean_hausdorff_95' in result:
            report.append(f"- **Mean HD95**: {result['mean_hausdorff_95']:.2f} ± {result.get('std_hausdorff_95', 0):.2f} mm")
        
        if 'mean_volume_similarity' in result:
            report.append(f"- **Mean Volume Similarity**: {result['mean_volume_similarity']:.4f} ± {result.get('std_volume_similarity', 0):.4f}")
        
        report.append("")
    
    # Best performing model
    report.append("## Best Performing Model\n")
    
    best_model = None
    best_dice = 0
    for model_name, result in results.items():
        dice = result.get('mean_dice_no_bg', 0)
        if dice > best_dice:
            best_dice = dice
            best_model = model_name
    
    if best_model:
        report.append(f"**{best_model}** achieved the highest mean Dice score of **{best_dice:.4f}**\n")
        
        # Recommendations
        report.append("### Recommendations")
        report.append(f"1. Use **{best_model}** for production deployment")
        report.append("2. Consider ensemble methods combining top models for improved performance")
        report.append("3. Focus optimization on structures with lower Dice scores (SO, ON)")
    
    # Environment information
    report.append("\n## Environment Information\n")
    if histories:
        # Get environment info from first available history
        first_history = next(iter(histories.values()))
        env_info = first_history.get('environment', {})
        report.append(f"- **Python**: {env_info.get('python_version', 'N/A')}")
        report.append(f"- **PyTorch**: {env_info.get('pytorch_version', 'N/A')}")
        report.append(f"- **CUDA**: {env_info.get('cuda_version', 'N/A')}")
        report.append(f"- **GPU**: {env_info.get('gpu_name', 'N/A')}")
        report.append(f"- **Platform**: {env_info.get('platform', 'N/A')}")
    
    return '\n'.join(report)


def markdown_to_html(markdown_content):
    """Convert Markdown to HTML (requires markdown package)"""
    try:
        import markdown
        html_template = """
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>TOM500 Evaluation Report</title>
    <style>
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
            line-height: 1.6;
            color: #333;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background: #f5f5f5;
        }
        h1, h2, h3, h4 {
            color: #2c3e50;
        }
        table {
            border-collapse: collapse;
            width: 100%;
            margin: 20px 0;
            background: white;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        th, td {
            text-align: left;
            padding: 12px;
            border-bottom: 1px solid #ddd;
        }
        th {
            background-color: #3498db;
            color: white;
        }
        tr:hover {
            background-color: #f5f5f5;
        }
        code {
            background: #f4f4f4;
            padding: 2px 4px;
            border-radius: 3px;
        }
        .container {
            background: white;
            padding: 30px;
            border-radius: 8px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }
    </style>
</head>
<body>
    <div class="container">
        {content}
    </div>
</body>
</html>
"""
        md = markdown.Markdown(extensions=['tables', 'fenced_code'])
        html_content = md.convert(markdown_content)
        return html_template.format(content=html_content)
    except ImportError:
        print("Warning: 'markdown' package not installed. Install with: pip install markdown")
        return None


def main():
    """Main function"""
    args = parse_args()
    
    # Load results
    print("Loading evaluation results...")
    results = load_evaluation_results(args.results_dir)
    
    if not results:
        print(f"No evaluation results found in {args.results_dir}")
        return 1
    
    print(f"Found results for {len(results)} models: {', '.join(results.keys())}")
    
    # Load training histories
    print("Loading training histories...")
    histories = load_training_history()
    
    # Generate report
    print("Generating report...")
    markdown_report = generate_markdown_report(results, histories)
    
    # Save report
    output_path = Path(args.output)
    
    if args.format == 'markdown':
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(markdown_report)
        print(f"Markdown report saved to: {output_path}")
    
    elif args.format == 'html':
        html_content = markdown_to_html(markdown_report)
        if html_content:
            html_path = output_path.with_suffix('.html')
            with open(html_path, 'w', encoding='utf-8') as f:
                f.write(html_content)
            print(f"HTML report saved to: {html_path}")
        else:
            # Fallback to markdown
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(markdown_report)
            print(f"Markdown report saved to: {output_path}")
    
    print("\nReport generation completed!")
    return 0


if __name__ == "__main__":
    exit(main())