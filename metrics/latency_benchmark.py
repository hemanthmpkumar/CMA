"""
Latency benchmarking utilities for CMA evaluation
"""
import time
import numpy as np
from typing import Callable, Dict, List, Tuple
import torch
from contextlib import contextmanager
import psutil
try:
    import GPUtil
except Exception:
    GPUtil = None
import threading
import queue

class LatencyProfiler:
    """Profiler for measuring latency and throughput"""
    
    def __init__(self, warmup_iters: int = 10):
        self.warmup_iters = warmup_iters
        self.measurements = []
        self.memory_samples = []
        self.cpu_samples = []
        self.gpu_samples = []
        
    @contextmanager
    def measure(self, name: str = "operation"):
        """Context manager for measuring operation latency"""
        start_time = time.perf_counter()
        start_memory = psutil.Process().memory_info().rss / 1024 / 1024  # MB
        
        try:
            yield
        finally:
            end_time = time.perf_counter()
            end_memory = psutil.Process().memory_info().rss / 1024 / 1024
            
            latency_ms = (end_time - start_time) * 1000
            memory_delta = end_memory - start_memory
            
            self.measurements.append({
                'name': name,
                'latency_ms': latency_ms,
                'memory_mb': memory_delta,
                'timestamp': time.time()
            })
    
    def benchmark_throughput(self,
                           func: Callable,
                           inputs: List,
                           batch_size: int = 1,
                           num_iterations: int = 100) -> Dict:
        """
        Benchmark throughput (queries per second)
        
        Args:
            func: Function to benchmark
            inputs: List of input samples
            batch_size: Batch size for processing
            num_iterations: Number of iterations
            
        Returns:
            Throughput statistics
        """
        print(f"Benchmarking throughput with batch_size={batch_size}...")
        
        # Warmup
        print("  Warming up...")
        for i in range(self.warmup_iters):
            if i < len(inputs):
                func(inputs[i])
        
        # Measure throughput
        latencies = []
        all_outputs = []
        
        print("  Measuring throughput...")
        for i in range(num_iterations):
            batch_inputs = []
            for j in range(batch_size):
                idx = (i * batch_size + j) % len(inputs)
                batch_inputs.append(inputs[idx])
            
            start_time = time.perf_counter()
            outputs = func(batch_inputs) if batch_size > 1 else func(batch_inputs[0])
            end_time = time.perf_counter()
            
            latency_ms = (end_time - start_time) * 1000
            latencies.append(latency_ms)
            all_outputs.append(outputs)
            
            if (i + 1) % 10 == 0:
                avg_latency = np.mean(latencies[-10:])
                print(f"    Iteration {i + 1}/{num_iterations}, avg latency: {avg_latency:.2f}ms")
        
        # Calculate statistics
        latencies_array = np.array(latencies)
        
        throughput_qps = 1000 / (latencies_array / batch_size)  # Queries per second
        
        return {
            'throughput_mean': float(np.mean(throughput_qps)),
            'throughput_std': float(np.std(throughput_qps)),
            'throughput_p95': float(np.percentile(throughput_qps, 95)),
            'throughput_p99': float(np.percentile(throughput_qps, 99)),
            'latency_mean_ms': float(np.mean(latencies_array)),
            'latency_std_ms': float(np.std(latencies_array)),
            'latency_p95_ms': float(np.percentile(latencies_array, 95)),
            'latency_p99_ms': float(np.percentile(latencies_array, 99)),
            'batch_size': batch_size,
            'iterations': num_iterations
        }
    
    def benchmark_session_degradation(self,
                                    pipeline_func: Callable,
                                    session_depth: int = 50,
                                    num_sessions: int = 10) -> Dict:
        """
        Benchmark throughput degradation with session depth
        As shown in Figure 2 of the paper
        
        Args:
            pipeline_func: Function that processes queries in session context
            session_depth: Maximum session depth to test
            num_sessions: Number of sessions to average over
            
        Returns:
            Session degradation statistics
        """
        print(f"Benchmarking session degradation up to depth {session_depth}...")
        
        session_throughputs = []
        
        for depth in range(1, session_depth + 1):
            session_qps = []
            
            for session_idx in range(num_sessions):
                # Simulate session with given depth
                session_queries = [f"query_{depth}_{i}" for i in range(depth)]
                
                # Measure processing time for entire session
                start_time = time.perf_counter()
                
                for query in session_queries:
                    # Simulate query processing
                    pipeline_func(query)
                
                end_time = time.perf_counter()
                
                # Calculate QPS for this session
                session_time = end_time - start_time
                session_qps.append(depth / session_time)
            
            avg_qps = np.mean(session_qps)
            session_throughputs.append(avg_qps)
            
            print(f"  Depth {depth}: {avg_qps:.1f} QPS")
        
        # Calculate degradation metrics
        baseline_qps = session_throughputs[0] if session_throughputs else 0
        degradation_at_30 = session_throughputs[29] / baseline_qps if baseline_qps > 0 else 0
        
        return {
            'session_throughputs': session_throughputs,
            'baseline_qps': baseline_qps,
            'degradation_at_30': degradation_at_30,
            'final_qps': session_throughputs[-1] if session_throughputs else 0,
            'degradation_curve': [qps / baseline_qps if baseline_qps > 0 else 0
                                 for qps in session_throughputs]
        }
    
    def measure_memory_footprint(self,
                               func: Callable,
                               inputs: List,
                               interval: float = 0.1) -> Dict:
        """
        Measure memory footprint during execution
        
        Args:
            func: Function to profile
            inputs: Input samples
            interval: Sampling interval in seconds
            
        Returns:
            Memory usage statistics
        """
        print("Measuring memory footprint...")
        
        memory_samples = []
        stop_sampling = False
        
        def sample_memory():
            """Background thread for memory sampling"""
            while not stop_sampling:
                memory_mb = psutil.Process().memory_info().rss / 1024 / 1024
                self.memory_samples.append(memory_mb)
                time.sleep(interval)
        
        # Start memory sampling thread
        sampler_thread = threading.Thread(target=sample_memory)
        sampler_thread.start()
        
        # Run function
        start_time = time.time()
        outputs = []
        
        for i, inp in enumerate(inputs):
            output = func(inp)
            outputs.append(output)
            
            if (i + 1) % 10 == 0:
                print(f"  Processed {i + 1}/{len(inputs)} samples")
        
        # Stop sampling
        stop_sampling = True
        sampler_thread.join()
        
        execution_time = time.time() - start_time
        
        # Calculate memory statistics
        if self.memory_samples:
            memory_array = np.array(self.memory_samples)
            
            return {
                'peak_memory_mb': float(np.max(memory_array)),
                'avg_memory_mb': float(np.mean(memory_array)),
                'memory_std_mb': float(np.std(memory_array)),
                'memory_growth_mb': float(memory_array[-1] - memory_array[0]),
                'execution_time_sec': execution_time,
                'num_samples': len(memory_array),
                'memory_timeline': memory_array.tolist()
            }
        else:
            return {'error': 'No memory samples collected'}
    
    def compare_latency_distributions(self,
                                    methods: Dict[str, Callable],
                                    test_inputs: List,
                                    num_runs: int = 100) -> Dict:
        """
        Compare latency distributions of multiple methods
        
        Args:
            methods: Dictionary of method names to functions
            test_inputs: Test inputs
            num_runs: Number of runs per method
            
        Returns:
            Comparison statistics
        """
        print(f"Comparing {len(methods)} methods over {num_runs} runs...")
        
        results = {}
        
        for method_name, method_func in methods.items():
            print(f"  Benchmarking {method_name}...")
            
            latencies = []
            
            # Warmup
            for i in range(self.warmup_iters):
                if i < len(test_inputs):
                    method_func(test_inputs[i])
            
            # Measure
            for run in range(num_runs):
                input_idx = run % len(test_inputs)
                
                start_time = time.perf_counter()
                method_func(test_inputs[input_idx])
                end_time = time.perf_counter()
                
                latency_ms = (end_time - start_time) * 1000
                latencies.append(latency_ms)
            
            # Calculate statistics
            latencies_array = np.array(latencies)
            
            results[method_name] = {
                'mean_latency_ms': float(np.mean(latencies_array)),
                'median_latency_ms': float(np.median(latencies_array)),
                'std_latency_ms': float(np.std(latencies_array)),
                'p95_latency_ms': float(np.percentile(latencies_array, 95)),
                'p99_latency_ms': float(np.percentile(latencies_array, 99)),
                'min_latency_ms': float(np.min(latencies_array)),
                'max_latency_ms': float(np.max(latencies_array)),
                'throughput_qps': 1000 / float(np.mean(latencies_array)),
                'num_runs': num_runs
            }
        
        # Calculate relative improvements
        if len(results) >= 2:
            baseline_name = list(results.keys())[0]
            baseline_latency = results[baseline_name]['mean_latency_ms']
            
            for method_name in list(results.keys())[1:]:
                method_latency = results[method_name]['mean_latency_ms']
                improvement = (baseline_latency - method_latency) / baseline_latency * 100
                results[method_name]['improvement_vs_baseline_percent'] = improvement
        
        return results

def simulate_siw_latency(session_depth: int) -> float:
    """
    Simulate SIW (Semantic Intent Weaver) latency
    Based on O(V²) complexity mentioned in paper
    
    Args:
        session_depth: Number of queries in session
        
    Returns:
        Simulated latency in milliseconds
    """
    # SIW has O(V²) complexity for hypergraph Laplacian
    base_latency = 120  # ms for single query
    complexity_factor = (session_depth ** 2) / 100  # Quadratic scaling
    
    return base_latency + complexity_factor

def simulate_cma_latency(session_depth: int) -> float:
    """
    Simulate CMA latency
    Based on O(1) substrate updates mentioned in paper
    
    Args:
        session_depth: Number of queries in session
        
    Returns:
        Simulated latency in milliseconds
    """
    # CMA has O(1) complexity for substrate updates
    base_latency = 48  # ms (from paper results)
    # Minimal increase with session depth
    depth_factor = session_depth * 0.1
    
    return base_latency + depth_factor

def generate_latency_comparison_data(max_depth: int = 50) -> Dict:
    """
    Generate latency comparison data between SIW and CMA
    
    Args:
        max_depth: Maximum session depth to simulate
        
    Returns:
        Comparison data for plotting
    """
    depths = list(range(1, max_depth + 1))
    siw_latencies = [simulate_siw_latency(d) for d in depths]
    cma_latencies = [simulate_cma_latency(d) for d in depths]
    
    # Calculate throughput (QPS = 1000 / latency_ms)
    siw_throughput = [1000 / l if l > 0 else 0 for l in siw_latencies]
    cma_throughput = [1000 / l if l > 0 else 0 for l in cma_latencies]
    
    return {
        'depths': depths,
        'siw_latency_ms': siw_latencies,
        'cma_latency_ms': cma_latencies,
        'siw_throughput_qps': siw_throughput,
        'cma_throughput_qps': cma_throughput,
        'improvement_ratio': [siw / cma if cma > 0 else 0
                            for siw, cma in zip(siw_latencies, cma_latencies)]
    }
