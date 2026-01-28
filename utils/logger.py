"""
Logging utilities for CMA experiments
"""
import logging
import sys
import json
import time
from datetime import datetime
from typing import Dict, Any, Optional
import pandas as pd
from pathlib import Path

class ExperimentLogger:
    """Custom logger for CMA experiments"""
    
    def __init__(self,
                 log_file: str = 'cma_experiment.log',
                 log_level: str = 'INFO',
                 console_output: bool = True):
        """
        Args:
            log_file: Path to log file
            log_level: Logging level
            console_output: Whether to output to console
        """
        self.log_file = log_file
        self.log_level = getattr(logging, log_level.upper())
        self.console_output = console_output
        
        # Create log directory if needed
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Configure logging
        self.logger = logging.getLogger('CMA_Experiment')
        self.logger.setLevel(self.log_level)
        
        # Clear existing handlers
        self.logger.handlers.clear()
        
        # File handler
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(self.log_level)
        
        # Console handler
        if console_output:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(self.log_level)
            console_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            console_handler.setFormatter(console_formatter)
            self.logger.addHandler(console_handler)
        
        # Formatter
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(formatter)
        
        self.logger.addHandler(file_handler)
        
        # Experiment metadata
        self.experiment_metadata = {}
        self.query_log = []
        self.metric_log = []
        
        self.start_time = time.time()
        
        self.logger.info(f"CMA Experiment Logger initialized. Log file: {log_file}")
    
    def log_experiment_start(self, config: Dict[str, Any]):
        """Log experiment start with configuration"""
        self.experiment_metadata = {
            'start_time': datetime.now().isoformat(),
            'config': config,
            'host': sys.platform,
            'python_version': sys.version
        }
        
        self.logger.info("=" * 60)
        self.logger.info("CMA EXPERIMENT STARTED")
        self.logger.info("=" * 60)
        self.logger.info(f"Configuration: {json.dumps(config, indent=2)}")
    
    def log_experiment_end(self, results: Dict[str, Any]):
        """Log experiment end with results"""
        duration = time.time() - self.start_time
        
        self.experiment_metadata.update({
            'end_time': datetime.now().isoformat(),
            'duration_seconds': duration,
            'total_queries': len(self.query_log),
            'results_summary': results
        })
        
        self.logger.info("=" * 60)
        self.logger.info("CMA EXPERIMENT COMPLETED")
        self.logger.info("=" * 60)
        self.logger.info(f"Duration: {duration:.2f} seconds")
        self.logger.info(f"Total queries processed: {len(self.query_log)}")
        self.logger.info(f"Results summary: {json.dumps(results, indent=2)}")
    
    def log_query_processing(self,
                           query: str,
                           scope: str,
                           ips_score: float,
                           latency: float,
                           retrieved_count: int,
                           additional_info: Optional[Dict] = None):
        """Log query processing details"""
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'query': query,
            'scope': scope,
            'ips_score': ips_score,
            'latency_ms': latency,
            'retrieved_count': retrieved_count,
            'additional_info': additional_info or {}
        }
        
        self.query_log.append(log_entry)
        
        # Log to file
        self.logger.debug(f"Query processed: '{query}' | Scope: {scope} | "
                         f"IPS: {ips_score:.3f} | Latency: {latency:.2f}ms")
    
    def log_metric(self,
                  metric_name: str,
                  value: float,
                  stage: str = 'evaluation',
                  metadata: Optional[Dict] = None):
        """Log metric value"""
        metric_entry = {
            'timestamp': datetime.now().isoformat(),
            'metric': metric_name,
            'value': value,
            'stage': stage,
            'metadata': metadata or {}
        }
        
        self.metric_log.append(metric_entry)
        
        self.logger.info(f"Metric [{stage}] {metric_name}: {value:.4f}")
    
    def log_substrate_update(self,
                           substrate_state: Dict,
                           query: str,
                           scope: str):
        """Log thematic substrate update"""
        self.logger.debug(f"Substrate updated | Scope: {scope} | "
                         f"IPS: {substrate_state.get('ips_score', 0):.3f} | "
                         f"Alpha: {substrate_state.get('alpha', 1):.3f} | "
                         f"Query: '{query}'")
    
    def log_jepa_training(self,
                         epoch: int,
                         loss: float,
                         learning_rate: float,
                         additional_metrics: Optional[Dict] = None):
        """Log JEPA training progress"""
        if epoch % 10 == 0 or epoch == 1:
            metrics_str = ""
            if additional_metrics:
                metrics_str = " | " + " | ".join([f"{k}: {v:.4f}" for k, v in additional_metrics.items()])
            
            self.logger.info(f"Epoch {epoch:4d} | Loss: {loss:.4f} | "
                           f"LR: {learning_rate:.6f}{metrics_str}")
    
    def log_error(self,
                 error_type: str,
                 error_message: str,
                 context: Optional[Dict] = None):
        """Log error with context"""
        error_entry = {
            'timestamp': datetime.now().isoformat(),
            'error_type': error_type,
            'error_message': error_message,
            'context': context or {}
        }
        
        self.logger.error(f"{error_type}: {error_message}")
        if context:
            self.logger.error(f"Context: {json.dumps(context, indent=2)}")
    
    def log_warning(self,
                   warning_type: str,
                   warning_message: str,
                   context: Optional[Dict] = None):
        """Log warning with context"""
        self.logger.warning(f"{warning_type}: {warning_message}")
        if context:
            self.logger.warning(f"Context: {json.dumps(context, indent=2)}")
    
    def log_comparison_result(self,
                             method1: str,
                             method2: str,
                             metric: str,
                             value1: float,
                             value2: float,
                             improvement: float):
        """Log comparison result between methods"""
        self.logger.info(f"Comparison {method1} vs {method2}:")
        self.logger.info(f"  {metric}: {method1}={value1:.4f}, {method2}={value2:.4f}")
        self.logger.info(f"  Improvement: {improvement:+.2f}%")
    
    def save_logs(self, output_dir: str = 'logs'):
        """Save all logs to files"""
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # Save experiment metadata
        metadata_path = os.path.join(output_dir, 'experiment_metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(self.experiment_metadata, f, indent=2)
        
        # Save query log
        if self.query_log:
            query_log_path = os.path.join(output_dir, 'query_log.json')
            with open(query_log_path, 'w') as f:
                json.dump(self.query_log, f, indent=2)
        
        # Save metric log
        if self.metric_log:
            metric_log_path = os.path.join(output_dir, 'metric_log.json')
            with open(metric_log_path, 'w') as f:
                json.dump(self.metric_log, f, indent=2)
            
            # Also save as CSV for analysis
            metric_df = pd.DataFrame(self.metric_log)
            csv_path = os.path.join(output_dir, 'metric_log.csv')
            metric_df.to_csv(csv_path, index=False)
        
        # Save summary report
        summary = self.generate_summary_report()
        summary_path = os.path.join(output_dir, 'experiment_summary.md')
        with open(summary_path, 'w') as f:
            f.write(summary)
        
        self.logger.info(f"Logs saved to {output_dir}/")
    
    def generate_summary_report(self) -> str:
        """Generate Markdown summary report"""
        duration = time.time() - self.start_time
        
        # Calculate statistics
        total_queries = len(self.query_log)
        
        if self.query_log:
            avg_latency = sum(q['latency_ms'] for q in self.query_log) / total_queries
            avg_ips = sum(q['ips_score'] for q in self.query_log) / total_queries
        else:
            avg_latency = 0
            avg_ips = 0
        
        # Find metrics by stage
        eval_metrics = [m for m in self.metric_log if m['stage'] == 'evaluation']
        
        summary = f"""# CMA Experiment Summary Report

            ## Experiment Information
            - **Start Time**: {self.experiment_metadata.get('start_time', 'N/A')}
            - **Duration**: {duration:.2f} seconds
            - **Total Queries Processed**: {total_queries}
            - **Log File**: {self.log_file}

            ## Performance Statistics
            - **Average Query Latency**: {avg_latency:.2f} ms
            - **Average IPS Score**: {avg_ips:.3f}
            - **Throughput**: {total_queries / duration:.1f} QPS (queries per second)

            ## Evaluation Metrics
            """
        
        # Add evaluation metrics
        for metric in eval_metrics:
            summary += f"- **{metric['metric']}**: {metric['value']:.4f}\n"
        
        # Add configuration
        summary += f"""
                    ## Configuration
                    ```json
                    {json.dumps(self.experiment_metadata.get('config', {}), indent=2)}
                    Query Processing Summary
                    First query: {self.query_log[0]['query'] if self.query_log else 'N/A'}

                    Last query: {self.query_log[-1]['query'] if self.query_log else 'N/A'}

                    Scope changes: {sum(1 for q in self.query_log if q.get('scope_change', False))}

                    Memory Usage
                    Peak memory: {max(q.get('memory_usage_mb', 0) for q in self.query_log) if self.query_log else 0:.1f} MB

                    Average memory: {sum(q.get('memory_usage_mb', 0) for q in self.query_log) / total_queries if total_queries > 0 else 0:.1f} MB

                    Report generated at {datetime.now().isoformat()}
                    """
        return summary

    def setup_logging(log_level: str = 'INFO',
        log_file: Optional[str] = None,
        experiment_name: str = 'cma_experiment'):
        """Setup logging for CMA experiments"""
        if log_file is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            log_file = f'logs/{experiment_name}_{timestamp}.log'

        return ExperimentLogger(
            log_file=log_file,
            log_level=log_level,
            console_output=True
        )
    
    def log_experiment_to_wandb(config: Dict,
        metrics: Dict,
        experiment_name: str = "CMA_Experiment"):
        """Log experiment to Weights & Biases (optional)"""
        try:
            import wandb

            # Initialize wandb run
            wandb.init(project="CMA", name=experiment_name)
            
            # Log configuration
            wandb.config.update(config)
            
            # Log metrics
            for metric_name, value in metrics.items():
                if isinstance(value, dict):
                    wandb.log(value)
                else:
                    wandb.log({metric_name: value})
            
            # Finish run
            wandb.finish()
            
            print(f"Experiment logged to Weights & Biases: {experiment_name}")
            
        except ImportError:
            print("Weights & Biases not installed. Skipping wandb logging.")
        except Exception as e:
            print(f"Error logging to wandb: {e}")
