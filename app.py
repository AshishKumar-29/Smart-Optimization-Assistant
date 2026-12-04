import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import time
import tracemalloc
from pathlib import Path

from lcs import longest_common_subsequence
from knapsack import knapsack_01
from matrix_chain import matrix_chain_multiplication


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Smart Optimization Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# 2. PREMIUM DARK THEME CSS
# ==================================================

st.markdown("""
<style>
.stApp {
    background:
        radial-gradient(ellipse at 10% 0%, #20204b 0%, transparent 40%),
        radial-gradient(ellipse at 90% 10%, #152e55 0%, transparent 40%),
        #080d1c;
    color: #f1f5ff;
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111a32, #0a1022);
    border-right: 1px solid #26365c;
}
section[data-testid="stSidebar"] * {
    color: #e4eaff;
}
section[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 10px;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label {
    background: #151f3b;
    border: 1px solid #27375e;
    padding: 13px;
    border-radius: 12px;
    transition: 0.2s;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: #252e58;
    border-color: #8b5cf6;
}
h1, h2, h3 {
    color: #f4f6ff !important;
}
p, label, span {
    color: #d0d9f0;
}
.hero {
    background: linear-gradient(
        115deg,
        rgba(104, 50, 220, 0.35),
        rgba(13, 143, 210, 0.22),
        rgba(15, 30, 65, 0.85)
    );
    border: 1px solid #394b83;
    border-radius: 22px;
    padding: 28px;
    margin-bottom: 25px;
    box-shadow: 0 10px 35px rgba(0,0,0,0.25);
}
.hero-title {
    font-size: 34px;
    font-weight: 800;
    background: linear-gradient(90deg, #ffffff, #a78bfa, #38bdf8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero-subtitle {
    color: #b9c8e8;
    font-size: 15px;
    margin-top: 8px;
}
div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #172343, #10182e);
    border: 1px solid #344b78;
    padding: 18px;
    border-radius: 16px;
    box-shadow: 0 5px 20px rgba(0,0,0,0.2);
}
div[data-testid="stMetricLabel"] {
    color: #b8c8ed !important;
}
div[data-testid="stMetricValue"] {
    color: #ffffff !important;
}
.stTextInput input, .stNumberInput input {
    background: #111c36 !important;
    color: white !important;
    border: 1px solid #43547f !important;
    border-radius: 10px !important;
}
.stTextInput input:focus, .stNumberInput input:focus {
    border-color: #9b6dff !important;
}
.stButton > button {
    background: linear-gradient(100deg, #853bfa, #2869ed, #08a9cf) !important;
    color: #ffffff !important;
    border: 1px solid #8bbaff !important;
    border-radius: 11px;
    padding: 12px 22px;
    font-weight: 700;
    min-height: 45px;
    transition: 0.2s;
    opacity: 1 !important;
}
.stButton > button p {
    color: #ffffff !important;
    font-weight: 700 !important;
}
.stButton > button:hover {
    box-shadow: 0 0 20px rgba(125, 90, 255, 0.45);
    transform: translateY(-2px);
    color: #ffffff !important;
    border: 1px solid #ffffff !important;
}
.stButton > button:disabled {
    background: #344563 !important;
    color: #ffffff !important;
    opacity: 0.8 !important;
}
.panel {
    background: linear-gradient(145deg, #172442, #10182c);
    border: 1px solid #34466f;
    border-radius: 17px;
    padding: 20px;
    margin-bottom: 15px;
}
.insight {
    background: linear-gradient(110deg, #282052, #142c4b);
    border: 1px solid #7650c9;
    border-radius: 16px;
    padding: 18px;
    margin-top: 15px;
}
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: #111a32;
    padding: 8px;
    border-radius: 14px;
}
.stTabs [data-baseweb="tab"] {
    background: #182442;
    border-radius: 10px;
    color: white;
    padding: 12px 18px;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(100deg, #7535e9, #176bc8) !important;
}
div[data-testid="stDataFrame"] {
    border: 1px solid #394d78;
    border-radius: 12px;
    overflow: hidden;
}
hr {
    border-color: #293958;
}
.streamlit-expanderHeader {
    background: #172442;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. PERFORMANCE MEASUREMENT
# ==================================================

def measure_performance(function):
    tracemalloc.start()
    start_time = time.perf_counter()

    try:
        result = function()
        end_time = time.perf_counter()
        _, peak_memory = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    execution_time = (end_time - start_time) * 1000
    peak_memory_kb = peak_memory / 1024

    return result, execution_time, peak_memory_kb


# ==================================================
# 4. COMMON DISPLAY FUNCTIONS
# ==================================================

def show_performance(execution_time, memory):
    st.subheader("Performance Analytics")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            f"""
            <div style="
                background: linear-gradient(135deg, #172b50, #263f70);
                border: 1px solid #5275a8;
                border-radius: 14px;
                padding: 22px;
                text-align: center;
            ">
                <p style="color:#9fc5ff; font-size:14px;">EXECUTION TIME</p>
                <h2 style="color:#ffffff; margin:0;">{execution_time:.4f} ms</h2>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            f"""
            <div style="
                background: linear-gradient(135deg, #172b50, #263f70);
                border: 1px solid #5275a8;
                border-radius: 14px;
                padding: 22px;
                text-align: center;
            ">
                <p style="color:#9fc5ff; font-size:14px;">PEAK MEMORY USAGE</p>
                <h2 style="color:#ffffff; margin:0;">{memory:.2f} KB</h2>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown(
        """
        <p style="color:#EAF1FF; font-size:13px; margin-top:12px;">
            ℹ️ Measurements are taken during algorithm execution.
            Memory represents peak traced Python memory.
        </p>
        """,
        unsafe_allow_html=True
    )


def show_complexity(time_complexity, space_complexity):
    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            f"""
            <div class="panel">
                <h4>⏱️ Time Complexity</h4>
                <h2 style="color:#a78bfa">{time_complexity}</h2>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            f"""
            <div class="panel">
                <h4>💾 Space Complexity</h4>
                <h2 style="color:#38bdf8">{space_complexity}</h2>
            </div>
            """,
            unsafe_allow_html=True
        )


def save_graph(fig, filename):
    """Save a chart as a PNG inside the project's graphs folder."""
    graphs_dir = Path(__file__).resolve().parent / "graphs"
    graphs_dir.mkdir(parents=True, exist_ok=True)
    output_path = graphs_dir / filename
    fig.savefig(output_path, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
    return output_path


def show_dp_table(table, row_labels=None, col_labels=None, graph_filename="dp_table.png"):
    rows = len(table)
    cols = len(table[0]) if rows else 0

    if rows == 0 or cols == 0:
        st.warning("The DP table is empty.")
        return

    # Ensure labels always match the dimensions of the table.
    if row_labels is None or len(row_labels) != rows:
        row_labels = [f"Row {i}" for i in range(rows)]

    if col_labels is None or len(col_labels) != cols:
        col_labels = [f"Column {i}" for i in range(cols)]

    df = pd.DataFrame(
        table,
        index=row_labels,
        columns=col_labels
    )

    st.dataframe(df, use_container_width=True)

    if rows <= 16 and cols <= 16:
        st.markdown("#### DP Table Heatmap")

        # Convert numeric cells while safely ignoring values such as "-".
        numeric_table = (
            pd.DataFrame(table)
            .apply(pd.to_numeric, errors="coerce")
            .to_numpy(dtype=float)
        )

        fig, ax = plt.subplots(figsize=(9, 5))
        fig.patch.set_facecolor("#10182c")
        ax.set_facecolor("#10182c")

        masked_table = np.ma.masked_invalid(numeric_table)
        image = ax.imshow(
            masked_table,
            cmap="cool",
            aspect="auto"
        )

        for i in range(rows):
            for j in range(cols):
                value = table[i][j]

                if value == float("inf"):
                    display_value = "∞"
                elif pd.isna(numeric_table[i, j]):
                    display_value = str(value)
                else:
                    display_value = str(value)

                ax.text(
                    j,
                    i,
                    display_value,
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=9
                )

        ax.set_xticks(range(cols))
        ax.set_yticks(range(rows))
        ax.set_xticklabels(col_labels, color="white")
        ax.set_yticklabels(row_labels, color="white")
        ax.tick_params(colors="white")

        ax.set_title(
            "Dynamic Programming Visualization",
            color="white",
            fontsize=13,
            pad=15
        )

        colorbar = fig.colorbar(image, ax=ax)
        colorbar.ax.yaxis.set_tick_params(color="white")
        plt.setp(
            colorbar.ax.yaxis.get_ticklabels(),
            color="white"
        )

        fig.tight_layout()
        save_graph(fig, graph_filename)
        st.pyplot(fig)
        plt.close(fig)


def parse_numbers(text):
    values = [value.strip() for value in text.split(",")]

    if not values or any(value == "" for value in values):
        raise ValueError("Please enter comma-separated integers.")

    return [int(value) for value in values]


def show_success(message):
    st.markdown(
        f"""
        <div style="
            background-color: #123D32;
            border: 1px solid #20C997;
            border-radius: 10px;
            padding: 12px 16px;
            color: #FFFFFF;
            font-weight: 600;
        ">
            ✓ {message}
        </div>
        """,
        unsafe_allow_html=True
    )


# ==================================================
# 5. SIDEBAR
# ==================================================

with st.sidebar:
    st.markdown(
        """
        <div style="text-align:center; padding:20px 5px;">
            <div style="font-size:65px;">🧠</div>
            <h2 style="
                background:linear-gradient(90deg,#c084fc,#38bdf8);
                -webkit-background-clip:text;
                -webkit-text-fill-color:transparent;
                font-size:23px;
            ">
                Smart Optimization Assistant
            </h2>
            <p style="font-size:12px;color:#9eb3da;">
                Dynamic Programming Based Optimization System
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()
    st.markdown("### Navigation")

    page = st.radio(
        "Select Module",
        [
            "🏠 Dashboard",
            "🔗 LCS Analysis",
            "🎒 0/1 Knapsack",
            "🔷 Matrix Chain Multiplication",
            "📊 Performance Analytics",
            "ℹ️ About Project"
        ],
        label_visibility="collapsed"
    )

    st.divider()
    st.markdown(
        """
        <div class="insight" style="text-align:center;">
            <div style="font-size:35px;">🏆</div>
            <h4>Optimize Smarter</h4>
            <p style="font-size:12px;">Solve Problems Better!</p>
        </div>
        """,
        unsafe_allow_html=True
    )
    st.caption("DAA LAB 4 | Academic Project")


# ==================================================
# 6. MAIN HEADER
# ==================================================

st.markdown(
    """
    <div class="hero">
        <div class="hero-title">⚡ Smart Optimization Assistant</div>
        <div class="hero-subtitle">
            Explore Dynamic Programming Algorithms with
            Interactive Analysis & Visualization
        </div>
        <br>
        <span style="
            background:#153c3b;
            color:#4ade80;
            border:1px solid #287b6c;
            padding:7px 15px;
            border-radius:20px;
            font-size:12px;
            font-weight:bold;
        ">● DAA LAB 4</span>
    </div>
    """,
    unsafe_allow_html=True
)


# ==================================================
# 7. DASHBOARD HOME
# ==================================================

if page == "🏠 Dashboard":
    st.subheader("Welcome to the Optimization Workspace")
    st.write(
        "Analyze complex problems using three powerful "
        "Dynamic Programming algorithms."
    )

    col1, col2, col3, col4 = st.columns(4)

    dashboard_cards = [
        ("Algorithms", "03", "↑ Implemented"),
        ("DP Tables", "03", "↑ Visualized"),
        ("Analysis", "Real-Time", "↑ Performance"),
        ("Interface", "Interactive", "↑ User Inputs")
    ]

    for column, (heading, value, detail) in zip(
        [col1, col2, col3, col4],
        dashboard_cards
    ):
        with column:
            st.markdown(
                f"""
                <div style="background:#1b2b49; border:1px solid #5275a8;
                border-radius:14px; padding:20px;">
                    <p style="color:#b8cced; font-size:15px;">{heading}</p>
                    <h1 style="color:#ffffff; margin:0;">{value}</h1>
                    <p style="color:#55e6a5; font-size:14px;">{detail}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.divider()
    st.subheader("Available Algorithms")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown(
            """
            <div class="panel">
                <div style="font-size:38px;">🔗</div>
                <h3>Longest Common Subsequence</h3>
                <p>Find the longest common subsequence between two strings.</p>
                <hr>
                <b style="color:#c084fc;">O(m × n)</b>
                <p style="font-size:12px;">Sequence Analysis</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with c2:
        st.markdown(
            """
            <div class="panel">
                <div style="font-size:38px;">🎒</div>
                <h3>0/1 Knapsack</h3>
                <p>Maximize the total value within a limited capacity.</p>
                <hr>
                <b style="color:#38bdf8;">O(n × W)</b>
                <p style="font-size:12px;">Resource Allocation</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with c3:
        st.markdown(
            """
            <div class="panel">
                <div style="font-size:38px;">🔷</div>
                <h3>Matrix Chain Multiplication</h3>
                <p>Find the minimum cost multiplication order.</p>
                <hr>
                <b style="color:#4ade80;">O(n³)</b>
                <p style="font-size:12px;">Computation Optimization</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.divider()
    st.subheader("Why Dynamic Programming?")

    st.markdown(
        """
        <div class="insight">
            <h3>💡 Key Insight</h3>
            Dynamic Programming solves complex problems by breaking
            them into smaller overlapping subproblems and storing
            their results to avoid repeated calculations.
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("### Core Concepts")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
            **1. Optimal Substructure**

            An optimal solution can be constructed from optimal
            solutions of smaller subproblems.
            """
        )

    with col2:
        st.markdown(
            """
            **2. Overlapping Subproblems**

            The same smaller problems occur multiple times,
            so their results are stored and reused.
            """
        )


# ==================================================
# 8. LCS ANALYSIS
# ==================================================

elif page == "🔗 LCS Analysis":
    st.subheader("🔗 Longest Common Subsequence (LCS)")
    st.write(
        "Find the longest common subsequence between two strings "
        "using Dynamic Programming."
    )

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    col1, col2 = st.columns(2)

    with col1:
        text1 = st.text_input(
            "First String",
            value="AGGTAB",
            key="lcs_text1"
        )

    with col2:
        text2 = st.text_input(
            "Second String",
            value="GXTXAYB",
            key="lcs_text2"
        )

    calculate = st.button(
        "⚡ Calculate LCS",
        use_container_width=True,
        key="lcs_calculate"
    )
    st.markdown('</div>', unsafe_allow_html=True)

    if calculate:
        if not text1 or not text2:
            st.error("Please enter both strings.")
        elif len(text1) > 100 or len(text2) > 100:
            st.error("Please use strings of maximum 100 characters.")
        else:
            result, execution_time, memory = measure_performance(
                lambda: longest_common_subsequence(text1, text2)
            )

            show_success("LCS calculation completed successfully!")

            col1, col2, col3 = st.columns(3)
            col1.metric("LCS Length", result["length"])
            col2.metric(
                "LCS Sequence",
                result["sequence"] if result["sequence"] else "None"
            )
            col3.metric("Execution Time", f"{execution_time:.4f} ms")

            st.divider()
            st.subheader("Dynamic Programming Table")

            rows = [f"{i}:{ch}" for i, ch in enumerate("-" + text1)]
            cols = [f"{i}:{ch}" for i, ch in enumerate("-" + text2)]

            show_dp_table(result["table"], rows, cols, "lcs_dp_table.png")
            show_performance(execution_time, memory)

            st.subheader("Complexity Analysis")
            show_complexity("O(m × n)", "O(m × n)")

            st.markdown(
                """
                <div class="insight">
                    <b>💡 Algorithm Insight</b>
                    <p>
                    If two characters match, the algorithm adds one
                    to the diagonal DP value. Otherwise, it takes
                    the maximum of the top and left values.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )


# ==================================================
# 9. 0/1 KNAPSACK
# ==================================================

elif page == "🎒 0/1 Knapsack":
    st.subheader("🎒 0/1 Knapsack Optimization")
    st.write(
        "Select the best combination of items to maximize value "
        "within the available capacity."
    )

    st.markdown('<div class="panel">', unsafe_allow_html=True)

    weights_input = st.text_input(
        "Item Weights (comma separated)",
        value="2,3,4,5"
    )
    values_input = st.text_input(
        "Item Values (comma separated)",
        value="3,4,5,6"
    )
    capacity = st.number_input(
        "Knapsack Capacity",
        min_value=1,
        max_value=500,
        value=5,
        step=1
    )
    calculate = st.button(
        "⚡ Calculate Optimal Selection",
        use_container_width=True,
        key="knapsack_calculate"
    )

    st.markdown('</div>', unsafe_allow_html=True)

    if calculate:
        try:
            weights = parse_numbers(weights_input)
            values = parse_numbers(values_input)

            if not weights or len(weights) != len(values):
                st.error(
                    "Weights and values must have equal non-zero lengths."
                )
            elif len(weights) > 50:
                st.error("Maximum 50 items are allowed.")
            elif any(weight <= 0 for weight in weights):
                st.error("All weights must be positive.")
            elif any(value < 0 for value in values):
                st.error("Values cannot be negative.")
            else:
                result, execution_time, memory = measure_performance(
                    lambda: knapsack_01(weights, values, int(capacity))
                )

                show_success("Knapsack optimization completed!")

                total_weight = sum(
                    weights[i] for i in result["selected_items"]
                )

                col1, col2, col3 = st.columns(3)
                col1.metric("Maximum Value", result["max_value"])
                col2.metric(
                    "Selected Items",
                    len(result["selected_items"])
                )
                col3.metric(
                    "Total Weight",
                    f"{total_weight} / {capacity}"
                )

                st.divider()
                st.subheader("Selected Items")

                if result["selected_items"]:
                    selected_data = []

                    for index in result["selected_items"]:
                        selected_data.append({
                            "Item": f"Item {index + 1}",
                            "Weight": weights[index],
                            "Value": values[index]
                        })

                    st.dataframe(
                        pd.DataFrame(selected_data),
                        use_container_width=True,
                        hide_index=True
                    )
                else:
                    st.markdown(
                        """
                        <div style="
                            background-color: #1b2b49;
                            border: 1px solid #5275a8;
                            border-radius: 10px;
                            padding: 12px 16px;
                            color: #ffffff;
                            font-weight: 600;
                        ">
                            ℹ️ No items selected.
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                st.subheader("Item Value Comparison")
                fig, ax = plt.subplots(figsize=(9, 4))
                fig.patch.set_facecolor("#10182c")
                ax.set_facecolor("#10182c")

                ax.bar(
                    [f"Item {i + 1}" for i in range(len(weights))],
                    values
                )
                ax.set_ylabel("Value", color="white")
                ax.set_xlabel("Items", color="white")
                ax.set_title("Value of Available Items", color="white")
                ax.tick_params(colors="white")

                for spine in ax.spines.values():
                    spine.set_color("#52668f")

                fig.tight_layout()
                save_graph(fig, "knapsack_item_values.png")
                st.pyplot(fig)
                plt.close(fig)

                st.subheader("Dynamic Programming Table")
                show_dp_table(
                    result["table"],
                    [f"Items {i}" for i in range(len(weights) + 1)],
                    [f"W {i}" for i in range(int(capacity) + 1)],
                    "knapsack_dp_table.png"
                )

                show_performance(execution_time, memory)
                st.subheader("Complexity Analysis")
                show_complexity("O(n × W)", "O(n × W)")

                st.markdown(
                    """
                    <div class="insight">
                        <b>💡 Algorithm Insight</b>
                        <p>
                        Each item has two choices: include it or exclude it.
                        The algorithm selects the choice that gives the
                        maximum possible value.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        except ValueError:
            st.error("Please enter valid comma-separated integers.")


# ==================================================
# 10. MATRIX CHAIN MULTIPLICATION
# ==================================================

elif page == "🔷 Matrix Chain Multiplication":
    st.subheader("🔷 Matrix Chain Multiplication")
    st.write(
        "Find the optimal order of matrix multiplication "
        "with minimum scalar multiplication cost."
    )

    st.markdown('<div class="panel">', unsafe_allow_html=True)

    dimensions_input = st.text_input(
        "Matrix Dimensions (comma separated)",
        value="10,20,30,40,30"
    )
    st.caption(
        "Example: 10,20,30 means A1 = 10×20 and A2 = 20×30."
    )
    calculate = st.button(
        "⚡ Calculate Minimum Cost",
        use_container_width=True,
        key="matrix_calculate",
        type="primary"
    )

    st.markdown('</div>', unsafe_allow_html=True)

    if calculate:
        try:
            dimensions = parse_numbers(dimensions_input)

            if len(dimensions) < 2:
                st.error("Enter at least two dimensions.")
            elif len(dimensions) > 9:
                st.error("Maximum 8 matrices are allowed.")
            elif any(dimension <= 0 for dimension in dimensions):
                st.error("All dimensions must be positive.")
            else:
                result, execution_time, memory = measure_performance(
                    lambda: matrix_chain_multiplication(dimensions)
                )

                n = len(dimensions) - 1
                show_success("Matrix Chain optimization completed!")

                col1, col2, col3 = st.columns(3)
                col1.metric(
                    "Minimum Cost",
                    f"{result['minimum_cost']:,}"
                )
                col2.metric("Number of Matrices", n)
                col3.metric("Execution Time", f"{execution_time:.4f} ms")

                st.divider()
                st.subheader("Optimal Parenthesization")

                st.markdown(
                    f"""
                    <div style="
                        background-color: #1b2b49;
                        border: 1px solid #5275a8;
                        border-radius: 12px;
                        padding: 20px;
                        color: #ffffff;
                        font-size: 18px;
                        font-weight: 600;
                        font-family: monospace;
                        overflow-x: auto;
                    ">
                        {result["optimal_order"]}
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.subheader("Matrix Dimensions")
                matrix_data = []

                for i in range(n):
                    matrix_data.append({
                        "Matrix": f"A{i + 1}",
                        "Rows": dimensions[i],
                        "Columns": dimensions[i + 1]
                    })

                matrix_df = pd.DataFrame(matrix_data)

                styled_matrix_df = matrix_df.style.set_properties(
                    **{
                        "background-color": "#1b2b49",
                        "color": "#ffffff",
                        "border-color": "#5275a8"
                    }
                ).set_table_styles([
                    {
                        "selector": "th",
                        "props": [
                            ("background-color", "#263f70"),
                            ("color", "#ffffff"),
                            ("border", "1px solid #5275a8")
                        ]
                    }
                ])

                st.dataframe(
                    styled_matrix_df,
                    use_container_width=True,
                    hide_index=True
                )

                st.subheader("Dynamic Programming Cost Table")
                labels = [f"A{i}" for i in range(1, n + 1)]
                cost_table = []

                for i in range(1, n + 1):
                    row = []

                    for j in range(1, n + 1):
                        value = result["table"][i][j]
                        row.append("-" if i > j else value)

                    cost_table.append(row)

                show_dp_table(cost_table, labels, labels, "matrix_chain_cost_table.png")

                st.subheader("Optimal Split Table")
                split_table = []

                for i in range(1, n + 1):
                    row = []

                    for j in range(1, n + 1):
                        value = result["split_table"][i][j]
                        row.append("-" if i >= j else value)

                    split_table.append(row)

                show_dp_table(split_table, labels, labels, "matrix_chain_split_table.png")

                show_performance(execution_time, memory)
                st.subheader("Complexity Analysis")
                show_complexity("O(n³)", "O(n²)")

                st.markdown(
                    """
                    <div class="insight">
                        <b>💡 Algorithm Insight</b>
                        <p>
                        Different parenthesizations can produce different
                        computation costs. Dynamic Programming finds
                        the order that minimizes scalar multiplications.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        except ValueError:
            st.error("Please enter valid comma-separated integers.")


# ==================================================
# 11. PERFORMANCE ANALYTICS
# ==================================================

elif page == "📊 Performance Analytics":
    st.subheader("📊 Algorithm Performance Analytics")
    st.write(
        "Compare the theoretical complexity and measured "
        "performance of the implemented algorithms."
    )

    performance_data = pd.DataFrame({
        "Algorithm": [
            "LCS",
            "0/1 Knapsack",
            "Matrix Chain Multiplication"
        ],
        "Time Complexity": [
            "O(m × n)",
            "O(n × W)",
            "O(n³)"
        ],
        "Space Complexity": [
            "O(m × n)",
            "O(n × W)",
            "O(n²)"
        ],
        "Technique": [
            "Sequence Analysis",
            "Resource Allocation",
            "Computation Optimization"
        ]
    })

    st.subheader("Complexity Comparison")

    styled_performance = performance_data.style.set_properties(
        **{
            "background-color": "#1b2b49",
            "color": "#ffffff",
            "border-color": "#5275a8"
        }
    ).set_table_styles([
        {
            "selector": "th",
            "props": [
                ("background-color", "#263f70"),
                ("color", "#ffffff"),
                ("border", "1px solid #5275a8")
            ]
        }
    ])

    st.dataframe(
        styled_performance,
        use_container_width=True,
        hide_index=True
    )

    st.divider()
    st.subheader("Theoretical Time Complexity")

    fig, ax = plt.subplots(figsize=(10, 4))
    fig.patch.set_facecolor("#10182c")
    ax.set_facecolor("#10182c")

    algorithms = ["LCS", "0/1 Knapsack", "Matrix Chain"]
    complexity_levels = [2, 2, 3]

    bars = ax.bar(algorithms, complexity_levels)
    ax.set_ylabel(
        "Polynomial Degree (for fixed parameters)",
        color="white"
    )
    ax.set_title(
        "Growth Order of Algorithm Complexity",
        color="white"
    )
    ax.set_ylim(0, 4)
    ax.tick_params(colors="white")
    ax.set_yticks([1, 2, 3])
    ax.set_yticklabels(
        ["Not applicable", "Quadratic", "Cubic"],
        color="white"
    )

    for bar, label in zip(bars, ["O(mn)", "O(nW)", "O(n³)"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.08,
            label,
            ha="center",
            color="white"
        )

    for spine in ax.spines.values():
        spine.set_color("#52668f")

    fig.tight_layout()
    save_graph(fig, "performance_complexity.png")
    st.pyplot(fig)
    plt.close(fig)

    st.markdown(
        """
        <div style="
            background-color: #1b2b49;
            border: 1px solid #5275a8;
            border-radius: 10px;
            padding: 16px;
            color: #ffffff;
            font-size: 15px;
            line-height: 1.7;
        ">
            <b style="color: #75c9ff;">ℹ️ Chart Information</b>
            <p style="color: #ffffff; margin-bottom: 0;">
                This chart compares growth categories, not measured execution
                times. LCS and Knapsack have two input dimensions, so their
                costs depend on both parameters.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.subheader("Performance Measurement Method")
    st.write(
        """
        - Execution time is measured using Python's time.perf_counter().
        - Peak memory is measured using Python's tracemalloc module.
        - Measurements are collected while each algorithm runs.
        - Actual results depend on the input size and computer hardware.
        """
    )


# ==================================================
# 12. ABOUT PROJECT
# ==================================================

elif page == "ℹ️ About Project":
    st.subheader("About Smart Optimization Assistant")
    st.write(
        """
        Smart Optimization Assistant is a Dynamic Programming based
        application developed for the Design and Analysis of Algorithms
        laboratory.
        """
    )

    st.divider()
    st.subheader("Project Objectives")

    st.markdown("""
    - Implement three Dynamic Programming algorithms.
    - Solve real-world optimization problems.
    - Display intermediate DP table computations.
    - Generate optimal solutions.
    - Analyze time and space complexity.
    - Measure execution time and memory usage.
    - Visualize algorithm results.
    """)

    st.subheader("Implemented Algorithms")

    about_data = pd.DataFrame({
        "Algorithm": [
            "LCS",
            "0/1 Knapsack",
            "Matrix Chain Multiplication"
        ],
        "Time Complexity": [
            "O(m × n)",
            "O(n × W)",
            "O(n³)"
        ],
        "Space Complexity": [
            "O(m × n)",
            "O(n × W)",
            "O(n²)"
        ],
        "Technique": [
            "Sequence Analysis",
            "Resource Allocation",
            "Computation Optimization"
        ]
    })

    st.dataframe(
        about_data,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Technology Stack")
    tech1, tech2, tech3, tech4 = st.columns(4)

    tech1.metric("Language", "Python")
    tech2.metric("Interface", "Streamlit")
    tech3.metric("Data Analysis", "Pandas")
    tech4.metric("Visualization", "Matplotlib")

    st.divider()
    st.markdown(
        """
        <div class="insight">
            <h3>🧠 Dynamic Programming</h3>
            <p>
            Breaking complex problems into smaller subproblems,
            storing intermediate results and building optimal solutions.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )


# ==================================================
# 13. FOOTER
# ==================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; padding:15px;">
        <p style="color:#91a5ca; font-size:13px;">
            Smart Optimization Assistant | DAA Lab 4
        </p>
        <p style="color:#647da8; font-size:11px;">
            Dynamic Programming Based Optimization System
        </p>
    </div>
    """,
    unsafe_allow_html=True
)
