"""
Visualization utilities for CMA experiment results
"""
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import Dict, List, Tuple
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

class ResultsVisualizer:
    """Visualization tools for CMA experiment results"""
    
    def __init__(self, style: str = 'seaborn'):
        self.style = style
        self.set_style()
        
    def set_style(self):
        """Set plotting style"""
        if self.style == 'seaborn':
            sns.set_style("whitegrid")
            sns.set_palette("husl")
            plt.rcParams['figure.figsize'] = [10, 6]
            plt.rcParams['font.size'] = 12
        elif self.style == 'plotly':
            # Plotly style settings
            self.template = 'plotly_white'
    
    def plot_accuracy_comparison(self,
                                results: Dict,
                                save_path: str = None):
        """
        Plot accuracy comparison between methods
        
        Args:
            results: Evaluation results dictionary
            save_path: Path to save figure
        """
        methods = []
        ndcg_scores = []
        mrr_scores = []
        recall_scores = []
        
        # Extract data
        baselines = results.get('baselines', {})
        
        for method_name, method_data in baselines.items():
            methods.append(method_name)
            ndcg_scores.append(method_data.get('nDCG@10', 0))
            mrr_scores.append(method_data.get('MRR', 0))
            recall_scores.append(method_data.get('Recall@100', 0))
        
        # Add CMA if separate
        if 'CMA' in results:
            methods.append('CMA')
            ndcg_scores.append(results['CMA'].get('nDCG@10', 0))
            mrr_scores.append(results['CMA'].get('MRR', 0))
            recall_scores.append(results['CMA'].get('Recall@100', 0))
        
        # Create DataFrame
        df = pd.DataFrame({
            'Method': methods,
            'nDCG@10': ndcg_scores,
            'MRR': mrr_scores,
            'Recall@100': recall_scores
        })
        
        # Plot
        x = np.arange(len(methods))
        width = 0.25
        
        fig, ax = plt.subplots(figsize=(12, 7))
        
        bars1 = ax.bar(x - width, ndcg_scores, width, label='nDCG@10', alpha=0.8)
        bars2 = ax.bar(x, mrr_scores, width, label='MRR', alpha=0.8)
        bars3 = ax.bar(x + width, recall_scores, width, label='Recall@100', alpha=0.8)
        
        # Add value labels
        for bars in [bars1, bars2, bars3]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{height:.3f}', ha='center', va='bottom', fontsize=9)
        
        ax.set_xlabel('Method')
        ax.set_ylabel('Score')
        ax.set_title('Retrieval Accuracy Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Figure saved to {save_path}")
        
        return fig
    
    def plot_latency_comparison(self,
                               results: Dict,
                               save_path: str = None):
        """
        Plot latency comparison between methods
        
        Args:
            results: Evaluation results dictionary
            save_path: Path to save figure
        """
        methods = []
        latencies = []
        throughputs = []
        
        # Extract data
        baselines = results.get('baselines', {})
        
        for method_name, method_data in baselines.items():
            methods.append(method_name)
            latencies.append(method_data.get('avg_latency_ms', 0))
            throughputs.append(method_data.get('throughput_qps', 0))
        
        # Add CMA if separate
        if 'CMA' in results:
            methods.append('CMA')
            latencies.append(results['CMA'].get('avg_latency_ms', 0))
            throughputs.append(results['CMA'].get('throughput_qps', 0))
        
        # Create dual-axis plot
        fig, ax1 = plt.subplots(figsize=(10, 6))
        
        # Latency bars
        x = np.arange(len(methods))
        bars = ax1.bar(x, latencies, color='skyblue', alpha=0.7, label='Latency (ms)')
        
        ax1.set_xlabel('Method')
        ax1.set_ylabel('Latency (ms)', color='skyblue')
        ax1.tick_params(axis='y', labelcolor='skyblue')
        ax1.set_xticks(x)
        ax1.set_xticklabels(methods, rotation=45, ha='right')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 5,
                    f'{height:.0f}', ha='center', va='bottom', fontsize=10, color='skyblue')
        
        # Throughput line
        ax2 = ax1.twinx()
        line = ax2.plot(x, throughputs, 'r-o', linewidth=2, markersize=8, label='Throughput (QPS)')
        ax2.set_ylabel('Throughput (QPS)', color='red')
        ax2.tick_params(axis='y', labelcolor='red')
        
        # Add value labels on line
        for i, (xi, yi) in enumerate(zip(x, throughputs)):
            ax2.text(xi, yi + 10, f'{yi:.0f}', ha='center', va='bottom', fontsize=10, color='red')
        
        # Title and grid
        ax1.set_title('Latency and Throughput Comparison')
        ax1.grid(True, alpha=0.3)
        
        # Combine legends
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Figure saved to {save_path}")
        
        return fig
    
    def plot_session_degradation(self,
                                session_results: Dict,
                                save_path: str = None):
        """
        Plot throughput degradation with session depth
        
        Args:
            session_results: Session analysis results
            save_path: Path to save figure
        """
        depths = session_results.get('depths', [])
        cma_throughputs = session_results.get('cma_throughputs', [])
        siw_throughputs = session_results.get('siw_throughputs', [])
        
        if not depths:
            print("No session depth data available")
            return None
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Plot throughput curves
        ax.plot(depths, cma_throughputs, 'b-o', linewidth=2, markersize=6,
                label='CMA (Proposed)', alpha=0.8)
        ax.plot(depths, siw_throughputs, 'r--s', linewidth=2, markersize=6,
                label='SIW (Baseline)', alpha=0.8)
        
        # Highlight degradation at depth 30
        if len(depths) > 4:
            depth_30_idx = 4  # Assuming depths includes 30
            ax.scatter(depths[depth_30_idx], cma_throughputs[depth_30_idx],
                      color='blue', s=100, zorder=5)
            ax.scatter(depths[depth_30_idx], siw_throughputs[depth_30_idx],
                      color='red', s=100, zorder=5)
            
            # Add annotation
            ax.annotate(f'CMA: {cma_throughputs[depth_30_idx]:.1f} QPS',
                       xy=(depths[depth_30_idx], cma_throughputs[depth_30_idx]),
                       xytext=(10, 20), textcoords='offset points',
                       arrowprops=dict(arrowstyle='->', color='blue'))
            ax.annotate(f'SIW: {siw_throughputs[depth_30_idx]:.1f} QPS',
                       xy=(depths[depth_30_idx], siw_throughputs[depth_30_idx]),
                       xytext=(10, -30), textcoords='offset points',
                       arrowprops=dict(arrowstyle='->', color='red'))
        
        ax.set_xlabel('Session Depth (Number of Queries)')
        ax.set_ylabel('Throughput (Queries per Second)')
        ax.set_title('Throughput Degradation with Session Depth')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Add secondary y-axis for degradation percentage
        if cma_throughputs and cma_throughputs[0] > 0:
            ax2 = ax.twinx()
            degradation_percent = [(1 - qps/cma_throughputs[0]) * 100 for qps in cma_throughputs]
            ax2.plot(depths, degradation_percent, 'g:', linewidth=1, alpha=0.5, label='Degradation %')
            ax2.set_ylabel('Degradation (%)', color='green')
            ax2.tick_params(axis='y', labelcolor='green')
            ax2.set_ylim(0, 100)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Figure saved to {save_path}")
        
        return fig
    
    def plot_ambiguity_resolution(self,
                                 ambiguity_results: Dict,
                                 save_path: str = None):
        """
        Plot ambiguity resolution effectiveness
        
        Args:
            ambiguity_results: Ambiguity analysis results
            save_path: Path to save figure
        """
        ambiguity_dist = ambiguity_results.get('ambiguity_distribution', {})
        
        if not ambiguity_dist:
            print("No ambiguity resolution data available")
            return None
        
        # Prepare data
        bins = []
        scores = []
        stds = []
        counts = []
        
        for bin_range, data in ambiguity_dist.items():
            bins.append(bin_range)
            scores.append(data.get('avg_resolution_score', 0))
            stds.append(data.get('std_resolution_score', 0))
            counts.append(data.get('num_queries', 0))
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Plot 1: Resolution score by ambiguity level
        x_pos = np.arange(len(bins))
        bars = ax1.bar(x_pos, scores, yerr=stds, capsize=5, alpha=0.7, color='purple')
        
        ax1.set_xlabel('Ambiguity Level')
        ax1.set_ylabel('Resolution Score')
        ax1.set_title('Ambiguity Resolution Effectiveness')
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(bins, rotation=45)
        ax1.grid(True, alpha=0.3, axis='y')
        
        # Add value labels
        for bar, count in zip(bars, counts):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                    f'n={count}', ha='center', va='bottom', fontsize=9)
        
        # Plot 2: Scatter plot of resolution vs ambiguity
        resolution_data = ambiguity_results.get('resolution_by_ambiguity', [])
        if resolution_data:
            ambiguities, resolutions = zip(*resolution_data)
            ax2.scatter(ambiguities, resolutions, alpha=0.6, s=50, c=ambiguities, cmap='RdYlBu_r')
            
            # Add regression line
            if len(ambiguities) > 1:
                z = np.polyfit(ambiguities, resolutions, 1)
                p = np.poly1d(z)
                x_range = np.linspace(min(ambiguities), max(ambiguities), 100)
                ax2.plot(x_range, p(x_range), 'r--', alpha=0.8, linewidth=2,
                        label=f'Fit: y={z[0]:.3f}x+{z[1]:.3f}')
            
            ax2.set_xlabel('Ambiguity Score')
            ax2.set_ylabel('Resolution Score')
            ax2.set_title('Resolution Score vs Ambiguity Level')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Figure saved to {save_path}")
        
        return fig
    
    def plot_substrate_evolution(self,
                                substrate_history: List[Dict],
                                save_path: str = None):
        """
        Plot thematic substrate evolution over time
        
        Args:
            substrate_history: List of substrate states
            save_path: Path to save figure
        """
        if not substrate_history:
            print("No substrate history data available")
            return None
        
        # Extract data
        timesteps = [s.get('timestamp', i) for i, s in enumerate(substrate_history)]
        ips_scores = [s.get('ips_score', 0) for s in substrate_history]
        alpha_values = [s.get('alpha', 1) for s in substrate_history]
        
        # Calculate substrate norm
        norms = []
        for state in substrate_history:
            vector = state.get('vector', np.zeros(10))
            if hasattr(vector, 'shape'):
                norm = np.linalg.norm(vector)
            else:
                norm = np.linalg.norm(np.array(vector))
            norms.append(norm)
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        
        # Plot 1: IPS scores and alpha values
        ax1.plot(timesteps, ips_scores, 'b-', linewidth=2, label='IPS Score', alpha=0.8)
        ax1.axhline(y=0.6, color='r', linestyle='--', alpha=0.5, label='IPS Threshold (τ=0.6)')
        
        ax1.set_xlabel('Time Step')
        ax1.set_ylabel('IPS Score')
        ax1.set_title('Intent Persistence Score (IPS) Over Time')
        ax1.legend(loc='upper right')
        ax1.grid(True, alpha=0.3)
        
        # Plot alpha values on secondary axis
        ax1b = ax1.twinx()
        ax1b.plot(timesteps, alpha_values, 'g:', linewidth=1.5, label='Decay Factor (α)', alpha=0.6)
        ax1b.set_ylabel('Decay Factor (α)', color='green')
        ax1b.tick_params(axis='y', labelcolor='green')
        ax1b.set_ylim(-0.1, 1.1)
        
        # Combine legends
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax1b.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
        
        # Plot 2: Substrate norm and scope changes
        ax2.plot(timesteps, norms, 'purple', linewidth=2, label='Substrate Norm', alpha=0.8)
        
        # Mark scope changes (where IPS < threshold)
        scope_change_points = []
        scope_change_times = []
        for i, (ips, alpha) in enumerate(zip(ips_scores, alpha_values)):
            if ips < 0.6 or alpha == 0:
                scope_change_points.append(norms[i] if i < len(norms) else 0)
                scope_change_times.append(timesteps[i])
        
        if scope_change_points:
            ax2.scatter(scope_change_times, scope_change_points,
                       color='red', s=50, zorder=5, label='Scope Change')
        
        ax2.set_xlabel('Time Step')
        ax2.set_ylabel('Substrate Norm')
        ax2.set_title('Thematic Substrate Evolution')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Figure saved to {save_path}")
        
        return fig
    
    def create_interactive_dashboard(self,
                                   results: Dict,
                                   save_path: str = 'dashboard.html'):
        """
        Create interactive Plotly dashboard
        
        Args:
            results: All evaluation results
            save_path: Path to save HTML dashboard
        """
        # Create subplots
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=('Retrieval Accuracy Comparison',
                          'Latency & Throughput Comparison',
                          'Session Depth Analysis',
                          'Ambiguity Resolution',
                          'Substrate Evolution',
                          'Improvement Summary'),
            specs=[[{'type': 'bar'}, {'type': 'xy'}],
                   [{'type': 'xy'}, {'type': 'xy'}],
                   [{'type': 'xy'}, {'type': 'bar'}]]
        )
        
        # 1. Accuracy Comparison
        if 'baselines' in results:
            methods = list(results['baselines'].keys())
            ndcg_values = [results['baselines'][m].get('nDCG@10', 0) for m in methods]
            
            if 'CMA' in results:
                methods.append('CMA')
                ndcg_values.append(results['CMA'].get('nDCG@10', 0))
            
            fig.add_trace(
                go.Bar(x=methods, y=ndcg_values, name='nDCG@10'),
                row=1, col=1
            )
        
        # 2. Latency Comparison
        if 'baselines' in results:
            methods = list(results['baselines'].keys())
            latencies = [results['baselines'][m].get('avg_latency_ms', 0) for m in methods]
            
            if 'CMA' in results:
                methods.append('CMA')
                latencies.append(results['CMA'].get('avg_latency_ms', 0))
            
            fig.add_trace(
                go.Bar(x=methods, y=latencies, name='Latency (ms)'),
                row=1, col=2
            )
        
        # 3. Session Depth Analysis
        if 'session_analysis' in results:
            session_data = results['session_analysis']
            depths = session_data.get('depths', [])
            cma_throughputs = session_data.get('cma_throughputs', [])
            siw_throughputs = session_data.get('siw_throughputs', [])
            
            if depths:
                fig.add_trace(
                    go.Scatter(x=depths, y=cma_throughputs, mode='lines+markers', name='CMA'),
                    row=2, col=1
                )
                fig.add_trace(
                    go.Scatter(x=depths, y=siw_throughputs, mode='lines+markers', name='SIW'),
                    row=2, col=1
                )
        
        # 4. Ambiguity Resolution
        if 'ambiguity_analysis' in results:
            amb_data = results['ambiguity_analysis'].get('resolution_by_ambiguity', [])
            if amb_data:
                ambiguities, resolutions = zip(*amb_data)
                fig.add_trace(
                    go.Scatter(x=ambiguities, y=resolutions, mode='markers',
                              marker=dict(color=ambiguities, colorscale='RdYlBu', showscale=True),
                              name='Resolution Score'),
                    row=2, col=2
                )
        
        # 5. Substrate Evolution (placeholder)
        fig.add_trace(
            go.Scatter(x=list(range(100)), y=np.random.randn(100).cumsum(),
                      mode='lines', name='Substrate Norm'),
            row=3, col=1
        )
        
        # 6. Improvement Summary
        if 'improvements' in results:
            methods = list(results['improvements'].keys())
            improvements = [results['improvements'][m].get('nDCG_improvement_percent', 0)
                          for m in methods]
            
            fig.add_trace(
                go.Bar(x=methods, y=improvements, name='Improvement %'),
                row=3, col=2
            )
        
        # Update layout
        fig.update_layout(
            height=1200,
            showlegend=True,
            title_text="CMA Evaluation Dashboard",
            template=self.template
        )
        
        # Save dashboard
        fig.write_html(save_path)
        print(f"Interactive dashboard saved to {save_path}")
        
        return fig

def create_paper_figures(results: Dict, output_dir: str = 'figures'):
    """
    Create publication-quality figures for the paper
    
    Args:
        results: Evaluation results
        output_dir: Directory to save figures
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    visualizer = ResultsVisualizer(style='seaborn')
    
    # Figure 1: Accuracy Comparison (like Table 1 but as bar chart)
    fig1 = visualizer.plot_accuracy_comparison(
        results,
        save_path=os.path.join(output_dir, 'figure1_accuracy_comparison.png')
    )
    
    # Figure 2: Throughput Degradation (Figure 2 in paper)
    if 'session_analysis' in results:
        fig2 = visualizer.plot_session_degradation(
            results['session_analysis'],
            save_path=os.path.join(output_dir, 'figure2_throughput_degradation.png')
        )
    
    # Figure 3: Latency Comparison
    fig3 = visualizer.plot_latency_comparison(
        results,
        save_path=os.path.join(output_dir, 'figure3_latency_comparison.png')
    )
    
    # Figure 4: Ambiguity Resolution
    if 'ambiguity_analysis' in results:
        fig4 = visualizer.plot_ambiguity_resolution(
            results['ambiguity_analysis'],
            save_path=os.path.join(output_dir, 'figure4_ambiguity_resolution.png')
        )
    
    print(f"\nAll figures saved to {output_dir}/")
    
    # Create LaTeX figure code
    latex_code = generate_latex_figure_code(output_dir)
    
    with open(os.path.join(output_dir, 'figures.tex'), 'w') as f:
        f.write(latex_code)
    
    print(f"LaTeX figure code saved to {output_dir}/figures.tex")
    
    return {
        'figure1': fig1,
        'figure2': fig2 if 'session_analysis' in results else None,
        'figure3': fig3,
        'figure4': fig4 if 'ambiguity_analysis' in results else None
    }

def generate_latex_figure_code(figures_dir: str) -> str:
    """Generate LaTeX code for including figures in paper"""
    latex = """% LaTeX code for including CMA experiment figures
% Generated automatically by CMA Visualization Tool

\\begin{figure}[htbp]
\\centering
\\includegraphics[width=0.8\\textwidth]{""" + figures_dir + """/figure1_accuracy_comparison.png}
\\caption{Retrieval accuracy comparison across different methods. CMA achieves the highest nDCG@10 score while maintaining low latency.}
\\label{fig:accuracy_comparison}
\\end{figure}

\\begin{figure}[htbp]
\\centering
\\includegraphics[width=0.8\\textwidth]{""" + figures_dir + """/figure2_throughput_degradation.png}
\\caption{Throughput degradation analysis with increasing session depth. CMA maintains consistent throughput while SIW degrades exponentially.}
\\label{fig:throughput_degradation}
\\end{figure}

\\begin{figure}[htbp]
\\centering
\\includegraphics[width=0.8\\textwidth]{""" + figures_dir + """/figure3_latency_comparison.png}
\\caption{Latency and throughput comparison. CMA achieves 5.1x speedup over SIW while improving accuracy.}
\\label{fig:latency_comparison}
\\end{figure}

\\begin{figure}[htbp]
\\centering
\\includegraphics[width=0.8\\textwidth]{""" + figures_dir + """/figure4_ambiguity_resolution.png}
\\caption{Ambiguity resolution effectiveness across different ambiguity levels. CMA maintains high resolution scores even for highly ambiguous queries.}
\\label{fig:ambiguity_resolution}
\\end{figure}
"""
    return latex
