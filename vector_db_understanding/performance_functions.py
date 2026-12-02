import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import time

from teaching_helpers import key_takeaways, simulated_note

def show_memory_optimization():
    st.markdown("""
    ### Memory Optimization - Making It Fit

    Memory optimization techniques to reduce storage requirements and improve performance.
    """)

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("#### 🎮 Interactive Memory Analysis")

        # Vector specifications
        dimensions = st.slider("Vector dimensions:", 128, 2048, 768)
        num_vectors = st.slider("Number of vectors:", 10000, 10000000, 1000000)

        # Different storage formats
        float32_size = dimensions * num_vectors * 4  # 32-bit float
        float16_size = dimensions * num_vectors * 2  # 16-bit float
        int8_size = dimensions * num_vectors * 1     # 8-bit integer
        binary_size = dimensions * num_vectors / 8   # 1 bit per dimension

        st.markdown("#### 💾 Storage Comparison")

        col_a, col_b, col_c, col_d = st.columns(4)
        with col_a:
            st.metric("32-bit Float", f"{float32_size / (1024**3):.2f} GB")
        with col_b:
            st.metric("16-bit Float", f"{float16_size / (1024**3):.2f} GB")
        with col_c:
            st.metric("8-bit Integer", f"{int8_size / (1024**3):.2f} GB")
        with col_d:
            st.metric("1-bit Binary", f"{binary_size / (1024**3):.3f} GB")
        st.caption(
            "Rule of thumb: **1 million × 768-dim float32 vectors ≈ 2.9 GB** of RAM, before the index. "
            "Formula: vectors × dimensions × bytes per number."
        )

        # Savings calculation
        savings_16 = ((float32_size - float16_size) / float32_size) * 100
        savings_8 = ((float32_size - int8_size) / float32_size) * 100

        st.success(f"💡 16-bit saves {savings_16:.1f}% storage!")
        st.success(f"💡 8-bit saves {savings_8:.1f}% storage!")
        st.success("💡 1-bit (binary) saves 96.9% storage — 32× smaller, but needs re-scoring to stay accurate.")

        # Quantization demo
        st.markdown("#### 🔧 Quantization Demo")
        st.caption("Each 32-bit number is rounded to fewer bits. 16-bit lines up almost exactly with the "
                   "original; 8-bit is slightly off — that small error is the accuracy you trade for 4× less memory.")

        original_vector = np.random.randn(dimensions) * 0.1

        # Quantize to different precisions
        quantized_16 = original_vector.astype(np.float16)
        quantized_8 = (original_vector * 127).astype(np.int8) / 127

        fig = go.Figure()

        # Show first 20 dimensions
        x_vals = list(range(min(20, dimensions)))

        fig.add_trace(go.Scatter(
            x=x_vals,
            y=original_vector[:len(x_vals)],
            mode='lines+markers',
            name='32-bit Float',
            line=dict(color='blue', width=2)
        ))

        fig.add_trace(go.Scatter(
            x=x_vals,
            y=quantized_16[:len(x_vals)],
            mode='lines+markers',
            name='16-bit Float',
            line=dict(color='green', width=2)
        ))

        fig.add_trace(go.Scatter(
            x=x_vals,
            y=quantized_8[:len(x_vals)],
            mode='lines+markers',
            name='8-bit Integer',
            line=dict(color='red', width=2)
        ))

        fig.update_layout(
            title='Vector Quantization Comparison (First 20 Dimensions)',
            xaxis_title='Dimension',
            yaxis_title='Value',
            height=400
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("#### 📊 Memory Optimization Techniques")

        st.markdown("**1. Vector Compression**")
        st.info("""
        - **Quantization**: Reduce precision (32-bit → 8-bit)
        - **Product Quantization**: Compress high-dimensional vectors
        - **Binary Quantization**: Convert to binary representations
        - **Sparse Representations**: Store only non-zero values
        """)

        st.markdown("**2. Memory Layout**")
        st.info("""
        - **Cache-friendly Access**: Optimize for CPU cache
        - **SIMD Alignment**: Align data for vector instructions
        - **Memory Pooling**: Reuse memory allocations
        - **Garbage Collection**: Minimize GC overhead
        """)

        st.markdown("**3. Storage Formats**")

        formats_data = {
            "Format": ["Dense", "Sparse", "Quantized", "Binary"],
            "Memory Usage": ["High", "Low", "Very Low", "Ultra Low"],
            "Accuracy": ["Perfect", "Perfect", "Good", "Limited"],
            "Speed": ["Fast", "Medium", "Fast", "Very Fast"]
        }

        df = pd.DataFrame(formats_data)
        st.table(df)

        st.markdown("#### 🎯 Memory Optimization Best Practices")
        st.success("""
        1. **Profile First**: Measure actual memory usage
        2. **Choose Right Format**: Match format to use case
        3. **Batch Operations**: Process vectors in batches
        4. **Cache Wisely**: Keep hot data in memory
        5. **Monitor Usage**: Track memory consumption
        """)

def show_computational_optimization():
    st.markdown("""
    ### Computational Optimization - Making It Fast

    Techniques to speed up vector operations and reduce computational overhead.
    """)

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("#### 🎮 Performance Comparison")

        # Simulate different optimization techniques
        num_vectors = st.slider("Number of vectors to process:", 1000, 1000000, 100000)
        dimensions = st.slider("Vector dimensions:", 128, 2048, 768)

        # Simulate processing times (ms)
        baseline_time = (num_vectors * dimensions) / 1000
        simd_time = baseline_time / 4  # SIMD is 4x faster
        gpu_time = baseline_time / 16  # GPU is 16x faster
        parallel_time = baseline_time / 8  # Parallel is 8x faster

        st.markdown("#### ⚡ Processing Time Comparison")

        col_a, col_b, col_c, col_d = st.columns(4)
        with col_a:
            st.metric("Baseline", f"{baseline_time:.1f} ms")
        with col_b:
            st.metric("SIMD", f"{simd_time:.1f} ms")
        with col_c:
            st.metric("Parallel", f"{parallel_time:.1f} ms")
        with col_d:
            st.metric("GPU", f"{gpu_time:.1f} ms")

        # Visualization
        techniques = ["Baseline", "SIMD", "Parallel", "GPU"]
        times = [baseline_time, simd_time, parallel_time, gpu_time]

        fig = go.Figure()

        fig.add_trace(go.Bar(
            x=techniques,
            y=times,
            name='Processing Time',
            marker_color=['red', 'orange', 'green', 'blue']
        ))

        fig.update_layout(
            title='Processing Time by Optimization Technique',
            xaxis_title='Technique',
            yaxis_title='Time (ms)',
            height=400
        )

        st.plotly_chart(fig, use_container_width=True)

        simulated_note("The speed-up factors above (4× / 8× / 16×)")

        st.markdown("#### 🔬 Real benchmark on this computer")
        st.caption("Same job — score one query against N vectors — written two ways. "
                   "NumPy hands the work to optimised C code that uses SIMD instructions.")
        bench_n = st.select_slider("Vectors to score:", [1_000, 5_000, 20_000], value=5_000, key="bench_n")
        if st.button("Run benchmark", key="run_bench"):
            rng = np.random.default_rng(0)
            data = rng.standard_normal((bench_n, 384)).astype(np.float32)
            query = rng.standard_normal(384).astype(np.float32)
            rows, q = data.tolist(), query.tolist()
            t0 = time.perf_counter()
            loop_scores = [sum(a * b for a, b in zip(row, q)) for row in rows]
            t_loop = (time.perf_counter() - t0) * 1000
            t0 = time.perf_counter()
            np_scores = data @ query
            t_np = (time.perf_counter() - t0) * 1000
            assert np.allclose(loop_scores, np_scores, atol=1e-2)
            c1, c2, c3 = st.columns(3)
            c1.metric("Pure Python loop", f"{t_loop:.1f} ms")
            c2.metric("NumPy (vectorised)", f"{t_np:.2f} ms")
            c3.metric("Speed-up", f"{t_loop / max(t_np, 1e-6):.0f}×")
            st.success("Same answers, measured on your machine. This is why vector databases are written "
                       "in C++/Rust with SIMD, never in plain Python loops.")

    with col2:
        st.markdown("#### 📊 Optimization Techniques")

        st.markdown("**1. SIMD Instructions**")
        st.info("""
        - **Vector Instructions**: Process multiple values simultaneously
        - **AVX/SSE**: Intel/AMD CPU vector extensions
        - **ARM NEON**: ARM CPU vector extensions
        - **4-8x Speedup**: Typical performance improvement
        """)

        st.markdown("**2. GPU Acceleration**")
        st.info("""
        - **CUDA**: NVIDIA GPU programming
        - **OpenCL**: Cross-platform GPU programming
        - **Massive Parallelism**: Thousands of cores
        - **10-100x Speedup**: For large datasets
        """)

        st.markdown("**3. Parallel Processing**")
        st.info("""
        - **Multi-threading**: Use all CPU cores
        - **Batch Processing**: Process multiple queries together
        - **Load Balancing**: Distribute work evenly
        - **2-8x Speedup**: Depending on core count
        """)

        st.markdown("#### 🎯 Implementation Guide")

        optimization_guide = {
            "Technique": ["SIMD", "GPU", "Parallel", "Batch"],
            "Complexity": ["Medium", "High", "Low", "Low"],
            "Speedup": ["4-8x", "10-100x", "2-8x", "2-4x"],
            "Best For": ["Medium datasets", "Large datasets", "Multi-core", "Multiple queries"]
        }

        df = pd.DataFrame(optimization_guide)
        st.table(df)

def show_query_optimization():
    st.markdown("""
    ### Query Optimization - Smart Search

    Techniques to make queries faster and more efficient.
    """)

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("#### 🎮 Query Performance Demo")

        # Simulate different query scenarios
        dataset_size = st.slider("Dataset size:", 10000, 10000000, 1000000)
        query_complexity = st.selectbox(
            "Query complexity:",
            ["Simple KNN", "Complex Filter + KNN", "Batch Queries", "Range Query"]
        )

        # Simulate query times
        base_time = dataset_size / 100000  # Base time in ms

        if "Simple" in query_complexity:
            query_time = base_time
            optimization = "No optimization needed"
        elif "Complex" in query_complexity:
            query_time = base_time * 3  # Slower due to filtering
            optimization = "Filter during the search (filterable HNSW / payload index), not after it"
        elif "Batch" in query_complexity:
            query_time = base_time / 5  # Faster due to batching
            optimization = "Batch processing"
        else:  # Range Query
            query_time = base_time * 1.5
            optimization = "Index optimization"

        st.markdown("#### 📊 Query Performance")
        st.metric("Query Time", f"{query_time:.1f} ms")
        st.info(f"💡 **Optimization**: {optimization}")

        simulated_note("Query times")

        # Query optimization techniques
        st.markdown("#### 🔧 Optimization Techniques")

        techniques = ["Filter Pushdown", "Index Selection", "Query Caching", "Batch Processing", "Early Termination"]
        improvements = ["2-5x", "5-20x", "10-100x", "3-10x", "2-3x"]

        fig = go.Figure()

        # Ranges like "2-5x": draw the low end as the bar and the high end as an error bar
        lows = [int(x.rstrip('x').split('-')[0]) for x in improvements]
        highs = [int(x.rstrip('x').split('-')[-1]) for x in improvements]
        fig.add_trace(go.Bar(
            x=techniques,
            y=lows,
            error_y=dict(type='data', symmetric=False, array=[h - l for h, l in zip(highs, lows)]),
            text=improvements,
            marker_color='lightblue'
        ))

        fig.update_layout(
            title='Query Optimization Speedup',
            xaxis_title='Technique',
            yaxis_title='Speedup Factor (typical range, log scale)',
            yaxis_type='log',
            height=400
        )

        st.plotly_chart(fig, use_container_width=True)
        st.caption("Typical ranges reported in practice — your gains depend on data and workload.")

    with col2:
        st.markdown("#### 📊 Query Optimization Strategies")
        st.warning("""
        **⚠️ The filtering trap (most common real problem):** "top 10 results where `lang = 'fr'`".
        - **Post-filter** (search, then drop non-French): you may end up with 2 results instead of 10
        - **Pre-filter** (find French docs, then brute-force them): correct but can be slow
        - **Filter during the search**: Qdrant's filterable HNSW, pgvector 0.8 iterative scans — create a
          **payload/metadata index** on the filtered field so the database can do this
        """)

        st.markdown("**1. Query Planning**")
        st.info("""
        - **Index Selection**: Choose best index for query
        - **Filter Pushdown**: Apply filters before vector search
        - **Query Rewriting**: Optimize query structure
        - **Cost Estimation**: Estimate execution cost
        """)

        st.markdown("**2. Caching Strategies**")
        st.info("""
        - **Query Caching**: Cache frequent queries
        - **Vector Caching**: Keep hot vectors in memory
        - **Result Caching**: Cache query results
        - **Index Caching**: Cache index structures
        """)

        st.markdown("**3. Batch Processing**")
        st.info("""
        - **Multiple Queries**: Process together for efficiency
        - **Vectorized Operations**: Use vectorized computations
        - **Memory Efficiency**: Reduce memory allocations
        - **Load Balancing**: Distribute queries evenly
        """)

        st.markdown("#### 🎯 Best Practices")
        st.success("""
        1. **Profile Queries**: Measure actual performance
        2. **Use Appropriate Indexes**: Match index to query type
        3. **Cache Aggressively**: Cache frequent queries
        4. **Batch When Possible**: Group similar queries
        5. **Monitor Performance**: Track query metrics
        """)

def show_performance_monitoring():
    st.markdown("""
    ### Performance Monitoring - Keep It Healthy

    Tools and techniques to monitor and optimize vector database performance.
    """)

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("#### 🎮 Performance Dashboard")

        # Simulate performance metrics
        st.markdown("#### 📊 Key Metrics")
        simulated_note("The dashboard values")

        # Simulate real-time metrics
        current_time = time.time()

        # Simulate varying metrics
        latency = 15 + 5 * np.sin(current_time / 10)
        throughput = 1000 + 200 * np.cos(current_time / 15)
        memory_usage = 65 + 10 * np.sin(current_time / 20)
        cpu_usage = 45 + 15 * np.cos(current_time / 12)

        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("Query Latency", f"{latency:.1f} ms", "↗️ 2.3 ms")
            st.metric("Memory Usage", f"{memory_usage:.1f}%", "↘️ 1.2%")
        with col_b:
            st.metric("Throughput", f"{throughput:.0f} QPS", "↗️ 45 QPS")
            st.metric("CPU Usage", f"{cpu_usage:.1f}%", "↘️ 3.1%")

        # Performance trend chart
        timestamps = np.linspace(current_time - 300, current_time, 30)  # Last 5 minutes
        latency_trend = 15 + 5 * np.sin(timestamps / 10) + np.random.normal(0, 1, 30)
        throughput_trend = 1000 + 200 * np.cos(timestamps / 15) + np.random.normal(0, 50, 30)

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=timestamps,
            y=latency_trend,
            mode='lines',
            name='Latency (ms)',
            line=dict(color='red')
        ))

        fig.add_trace(go.Scatter(
            x=timestamps,
            y=throughput_trend / 10,  # Scale for visibility
            mode='lines',
            name='Throughput (QPS/10)',
            line=dict(color='blue'),
            yaxis='y2'
        ))

        fig.update_layout(
            title='Performance Trends (Last 5 Minutes)',
            xaxis_title='Time',
            yaxis=dict(title='Latency (ms)', side='left'),
            yaxis2=dict(title='Throughput (QPS/10)', side='right', overlaying='y'),
            height=400
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("#### 📊 Monitoring Best Practices")

        st.markdown("**1. Key Metrics to Track**")
        st.info("""
        - **Latency**: Query response time
        - **Throughput**: Queries per second
        - **Memory Usage**: RAM consumption
        - **CPU Usage**: Processing load
        - **Disk I/O**: Storage performance
        - **Cache Hit Rate**: Cache effectiveness
        - **Recall@K** ⭐: are the results still *right*? Vector-DB specific — a fast search that
          misses the best documents looks healthy on every other metric. Check it weekly against a
          small set of exact-search answers.
        """)

        st.markdown("**2. Alerting Thresholds**")
        st.info("""
        - **Latency**: > 100ms (warning), > 500ms (critical)
        - **Memory**: > 80% (warning), > 95% (critical)
        - **CPU**: > 80% (warning), > 95% (critical)
        - **Error Rate**: > 1% (warning), > 5% (critical)
        """)

        st.markdown("**3. Performance Tools**")

        tools_data = {
            "Tool": ["Prometheus", "Grafana", "Custom Metrics", "APM Tools"],
            "Purpose": ["Metrics Collection", "Visualization", "Application Metrics", "End-to-end Monitoring"],
            "Best For": ["Infrastructure", "Dashboards", "Business Logic", "User Experience"]
        }

        df = pd.DataFrame(tools_data)
        st.table(df)

        st.markdown("#### 🎯 Optimization Actions")
        st.success("""
        1. **Set Baselines**: Establish performance baselines
        2. **Monitor Trends**: Track performance over time
        3. **Set Alerts**: Get notified of issues early
        4. **Regular Reviews**: Analyze performance weekly
        5. **Capacity Planning**: Plan for growth
        """)


def performance_takeaways():
    key_takeaways([
        "Memory ≈ vectors × dimensions × bytes; keep the hot vectors in RAM.",
        "Quantization (int8 ≈ 4×, binary ≈ 32× smaller) is the biggest single win; re-score top hits to keep accuracy.",
        "Use an index (HNSW) and filter *during* search with a payload index.",
        "Monitor **recall**, not just latency — fast but wrong is still wrong.",
    ])
