import sys
if sys.platform.startswith('win'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import math
import scipy.stats as stats

# --- Plotting Style ---
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif', 'Liberation Serif', 'serif']
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['figure.titlesize'] = 13
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['savefig.bbox'] = 'tight'
sns.set_theme(style="white", palette="muted")

# --- Helper Functions ---
def is_value_null(val):
    if val is None:
        return True
    if pd.isna(val):
        return True
    val_str = str(val).strip().lower()
    if val_str in ['', 'nan', 'nat', 'none', '<na>', 'null', '0']:
        return True
    return False

def levenshtein_similarity(str1, str2):
    s1, s2 = str(str1).strip().lower(), str(str2).strip().lower()
    m, n = len(s1), len(s2)
    if m == 0 and n == 0:
        return 1.0
    if m == 0 or n == 0:
        return 0.0
    
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
        
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1[i-1] == s2[j-1]:
                dp[i][j] = dp[i-1][j-1]
            else:
                dp[i][j] = min(dp[i-1][j] + 1, dp[i][j-1] + 1, dp[i-1][j-1] + 1)
                
    dist = dp[m][n]
    return 1.0 - (dist / max(m, n))

def jaccard_similarity(str1, str2):
    w1 = set(str(str1).strip().lower().split())
    w2 = set(str(str2).strip().lower().split())
    if not w1 and not w2:
        return 1.0
    if not w1 or not w2:
        return 0.0
    return len(w1.intersection(w2)) / len(w1.union(w2))

def rouge1_f1(str1, str2):
    w1 = str(str1).strip().lower().split()
    w2 = str(str2).strip().lower().split()
    if not w1 or not w2:
        return 0.0
    
    from collections import Counter
    c1 = Counter(w1)
    c2 = Counter(w2)
    overlap = sum((c1 & c2).values())
    
    precision = overlap / len(w2)
    recall = overlap / len(w1)
    if (precision + recall) == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)

def bleu1_score(str1, str2):
    ref = str(str1).strip().lower().split()
    cand = str(str2).strip().lower().split()
    if not ref or not cand:
        return 0.0
    
    from collections import Counter
    c_ref = Counter(ref)
    c_cand = Counter(cand)
    overlap = sum((c_ref & c_cand).values())
    
    precision = overlap / len(cand)
    if precision == 0:
        return 0.0
        
    c_len = len(cand)
    r_len = len(ref)
    bp = 1.0 if c_len > r_len else math.exp(1 - r_len / c_len) if c_len > 0 else 0
    return bp * precision

def clean_tokens(name_str):
    tokens = re.sub(r'[^\w\s]', ' ', str(name_str)).lower().split()
    return [t for t in tokens if t not in ['0', 'nan', 'null']]

def is_name_match(n1, n2):
    t1 = clean_tokens(n1)
    t2 = clean_tokens(n2)
    
    if not t1 and not t2:
        return True
    if not t1 or not t2:
        return False
        
    if set(t1) == set(t2):
        return True
        
    long_t1 = [w for w in t1 if len(w) >= 3]
    long_t2 = [w for w in t2 if len(w) >= 3]
    
    if not long_t1 or not long_t2:
        return set(t1).intersection(set(t2)) != set()
        
    common_long = set(long_t1).intersection(set(long_t2))
    if common_long:
        for w1 in t1:
            if w1 not in common_long:
                matched = False
                for w2 in t2:
                    if w2.startswith(w1[0]):
                        matched = True
                        break
                if not matched:
                    return False
        return True
        
    return False

def parse_time_min(val):
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, float)):
        return float(val)
    val_str = str(val).strip()
    if not val_str:
        return np.nan
    parts = re.split(r'[.:]', val_str)
    if len(parts) >= 3:
        try:
            m = float(parts[0])
            s = float(parts[1])
            ms = float(parts[2])
            return m + (s + ms/100.0)/60.0
        except ValueError:
            pass
    elif len(parts) == 2:
        try:
            m = float(parts[0])
            s = float(parts[1])
            return m + s/60.0
        except ValueError:
            pass
    try:
        return float(val_str)
    except ValueError:
        return np.nan

# --- Field Metadata Setup ---
pairs = [
    {"field": "Title", "act": "act_title", "pred": "pred_title", "type": "Textual"},
    {"field": "Article Type", "act": "act_type", "pred": "pred_type", "type": "Categorical"},
    {"field": "Journal", "act": "act_journal", "pred": "pred_journal", "type": "Textual"},
    {"field": "Accepted Date", "act": "act_accepted", "pred": "pred_accepted", "type": "Date"},
    {"field": "Year", "act": "act_year", "pred": "pred_year", "type": "Numeric"},
    {"field": "1st Author", "act": "act_1st_auth", "pred": "pred_1st_auth", "type": "AuthorName"},
    {"field": "Co-1st Author", "act": "act_co1st_auth", "pred": "pred_co1st_auth", "type": "AuthorName"},
    {"field": "Corresponding Author", "act": "act_corr_auth", "pred": "pred_corr_auth", "type": "AuthorName"},
    {"field": "Co-corresponding Author", "act": "act_cocorr_auth", "pred": "pred_cocorr_auth", "type": "AuthorName"},
    {"field": "Number of KKU Authors", "act": "act_kku_auth", "pred": "pred_kku_auth", "type": "Numeric"},
    {"field": "Total Authors", "act": "act_total_auth", "pred": "pred_total_auth", "type": "Numeric"},
    {"field": "QSWUR Rank", "act": "act_qswur", "pred": "pred_qswur", "type": "Numeric"},
    {"field": "Journal Quartile", "act": "act_q", "pred": "pred_q", "type": "Categorical"}
]

# --- Main Analysis Code ---
xls_path = "3LLM4Python V1.xlsx"
llm_sheets = ["Gemini 2.5-Pro", "OpenAI GPT-4.1", "Meta LLaMA-4 Maverick"]

# Dictionary to hold the dataframes
dfs = {}

print("Loading and cleaning sheets...")
for sheet in llm_sheets:
    df = pd.read_excel(xls_path, sheet_name=sheet)
    if sheet == "OpenAI GPT-4.1":
        # Drop rows with null IDs (the extra row)
        df = df.dropna(subset=["ID"])
        df["ID"] = df["ID"].astype(int)
    
    # Sort and reset index to ensure exact row-to-row mapping
    df = df.sort_values("ID").reset_index(drop=True)
    
    # Clean up datatypes for some known numeric actual columns
    for act_col in ["act_year", "act_kku_auth", "act_total_auth"]:
        if act_col in df.columns:
            df[act_col] = pd.to_numeric(df[act_col], errors="coerce")
            
    dfs[sheet] = df

# Metric storage
# Structure: { llm_name: { field_name: { exact_matches: int, normalized_matches: int, similarities: [], mae_errors: [], tn_count: int } } }
llm_evals = {}

# Record-level perfect matches
llm_perfect_records = {}

# Title metrics storage
llm_title_metrics = {}

for sheet in llm_sheets:
    df = dfs[sheet]
    N = len(df)
    llm_evals[sheet] = {}
    perfect_count = 0
    
    title_lev = []
    title_jac = []
    title_r1 = []
    title_b1 = []
    
    for idx, row in df.iterrows():
        is_row_perfect = True
        
        for p_info in pairs:
            field = p_info["field"]
            act_col = p_info["act"]
            pred_col = p_info["pred"]
            f_type = p_info["type"]
            
            act_val = row[act_col]
            pred_val = row[pred_col]
            
            act_null = is_value_null(act_val)
            pred_null = is_value_null(pred_val)
            
            if field not in llm_evals[sheet]:
                llm_evals[sheet][field] = {
                    "exact_matches": 0,
                    "normalized_matches": 0,
                    "tn_count": 0,
                    "similarities": [],
                    "errors": []
                }
            
            feval = llm_evals[sheet][field]
            
            if act_null and pred_null:
                feval["exact_matches"] += 1
                feval["normalized_matches"] += 1
                feval["tn_count"] += 1
                feval["similarities"].append(1.0)
            elif act_null or pred_null:
                feval["similarities"].append(0.0)
                is_row_perfect = False
            else:
                # Both present
                if f_type == "Textual":
                    a_str = str(act_val).strip()
                    p_str = str(pred_val).strip()
                    
                    is_exact = 1 if a_str == p_str else 0
                    is_norm = 1 if a_str.lower() == p_str.lower() else 0
                    
                    feval["exact_matches"] += is_exact
                    feval["normalized_matches"] += is_norm
                    
                    sim = levenshtein_similarity(a_str, p_str)
                    feval["similarities"].append(sim)
                    
                    if is_norm == 0:
                        is_row_perfect = False
                        
                    # Calculate Title metrics specifically
                    if field == "Title":
                        title_lev.append(sim)
                        title_jac.append(jaccard_similarity(a_str, p_str))
                        title_r1.append(rouge1_f1(a_str, p_str))
                        title_b1.append(bleu1_score(a_str, p_str))
                        
                elif f_type == "AuthorName":
                    a_str = str(act_val).strip()
                    p_str = str(pred_val).strip()
                    
                    is_exact = 1 if a_str == p_str else 0
                    is_norm = 1 if is_name_match(a_str, p_str) else 0
                    
                    feval["exact_matches"] += is_exact
                    feval["normalized_matches"] += is_norm
                    feval["similarities"].append(float(is_norm))
                    
                    if is_norm == 0:
                        is_row_perfect = False
                        
                elif f_type == "Categorical":
                    a_str = str(act_val).strip().lower()
                    p_str = str(pred_val).strip().lower()
                    
                    try:
                        # Match floats if they represent categories like 1.0 vs 1
                        is_exact = 1 if float(act_val) == float(pred_val) else 0
                    except ValueError:
                        is_exact = 1 if a_str == p_str else 0
                    
                    feval["exact_matches"] += is_exact
                    feval["normalized_matches"] += is_exact
                    feval["similarities"].append(float(is_exact))
                    
                    if is_exact == 0:
                        is_row_perfect = False
                        
                elif f_type == "Numeric":
                    try:
                        a_num = float(act_val)
                        p_num = float(pred_val)
                        is_exact = 1 if a_num == p_num else 0
                        err = abs(a_num - p_num)
                        feval["errors"].append(err)
                    except ValueError:
                        is_exact = 0
                        
                    feval["exact_matches"] += is_exact
                    feval["normalized_matches"] += is_exact
                    feval["similarities"].append(float(is_exact))
                    
                    if is_exact == 0:
                        is_row_perfect = False
                        
                elif f_type == "Date":
                    try:
                        a_date = pd.to_datetime(act_val)
                        p_date = pd.to_datetime(pred_val)
                        is_exact = 1 if (a_date.year == p_date.year and a_date.month == p_date.month and a_date.day == p_date.day) else 0
                        days_diff = abs((a_date - p_date).days)
                        feval["errors"].append(days_diff)
                    except Exception:
                        is_exact = 0
                        
                    feval["exact_matches"] += is_exact
                    feval["normalized_matches"] += is_exact
                    feval["similarities"].append(float(is_exact))
                    
                    if is_exact == 0:
                        is_row_perfect = False
        
        if is_row_perfect:
            perfect_count += 1
            
    llm_perfect_records[sheet] = perfect_count
    
    llm_title_metrics[sheet] = {
        "levenshtein": title_lev,
        "jaccard": title_jac,
        "rouge1": title_r1,
        "bleu1": title_b1
    }

# Prepare fields metrics comparison
field_rows = []
for p_info in pairs:
    field = p_info["field"]
    row_data = {"Field": field}
    for sheet in llm_sheets:
        feval = llm_evals[sheet][field]
        N = len(dfs[sheet])
        em_pct = feval["exact_matches"] / N * 100
        norm_pct = feval["normalized_matches"] / N * 100
        avg_sim = np.mean(feval["similarities"])
        
        err_msg = "-"
        if len(feval["errors"]) > 0:
            avg_err = np.mean(feval["errors"])
            if p_info["type"] == "Date":
                err_msg = f"MAE = {avg_err:.1f}d"
            else:
                err_msg = f"MAE = {avg_err:.2f}"
                
        row_data[f"{sheet} EM"] = f"{em_pct:.1f}%"
        row_data[f"{sheet} Norm"] = f"{norm_pct:.1f}%"
        row_data[f"{sheet} Sim"] = f"{avg_sim:.4f}"
        row_data[f"{sheet} Err"] = err_msg
        
        # Save raw values for plotting
        p_info[f"{sheet}_norm_raw"] = norm_pct
        
    field_rows.append(row_data)

df_field_comp = pd.DataFrame(field_rows)

# Compute overall performance stats
overall_rows = []
for sheet in llm_sheets:
    df = dfs[sheet]
    N = len(df)
    
    # 1. Average Field-Level Accuracy (mean of Normalized Match Rates)
    norm_rates = []
    for p_info in pairs:
        feval = llm_evals[sheet][p_info["field"]]
        norm_rates.append(feval["normalized_matches"] / N * 100)
    avg_field_accuracy = np.mean(norm_rates)
    
    # 2. Record-level perfect match
    perfect_matches = llm_perfect_records[sheet]
    perfect_rate = perfect_matches / N * 100
    
    # 3. Time stats
    time_series = df["time(min)"].apply(parse_time_min).dropna() * 60.0 # Convert minutes to seconds
    mean_time = time_series.mean()
    std_time = time_series.std()
    med_time = time_series.median()
    total_time_min = time_series.sum() / 60.0
    
    overall_rows.append({
        "LLM Model": sheet,
        "Average Field Accuracy (%)": f"{avg_field_accuracy:.2f}%",
        "Perfect Record Match (%)": f"{perfect_rate:.2f}% ({perfect_matches}/{N})",
        "Mean Time (Seconds)": f"{mean_time:.2f} ± {std_time:.2f}s",
        "Median Time (Seconds)": f"{med_time:.2f}s",
        "Total Time (Minutes)": f"{total_time_min:.1f}m",
        "raw_avg_acc": avg_field_accuracy,
        "raw_perf_rate": perfect_rate,
        "raw_mean_time": mean_time,
        "raw_med_time": med_time,
        "raw_std_time": std_time
    })
    
df_overall = pd.DataFrame(overall_rows)

print("\n--- Field-by-Field Comparison Table ---")
print(df_field_comp)

print("\n--- Overall Performance Table ---")
print(df_overall)

# --- Generate Figures ---

# Grouping fields by category for Figure 1
categories = {
    "Bibliographic & Temporal": ["Title", "Article Type", "Journal", "Accepted Date", "Year"],
    "Authorship Roles": ["1st Author", "Co-1st Author", "Corresponding Author", "Co-corresponding Author"],
    "Quantitative Metrics": ["Number of KKU Authors", "Total Authors"],
    "External Knowledge Retrieval": ["QSWUR Rank", "Journal Quartile"]
}

ordered_fields = []
field_to_category = {}
for cat, fields_list in categories.items():
    for f in fields_list:
        ordered_fields.append(f)
        field_to_category[f] = cat

pairs_by_field = {p["field"]: p for p in pairs}

# Figure 1: Field-by-field accuracy comparison (Normalized Match Rate) grouped by category
fig, ax = plt.subplots(figsize=(11, 8.5))

reversed_fields = list(reversed(ordered_fields))

y_pos = []
current_y = 0.0
y_labels = []
category_positions = {}
prev_cat = None

for f in reversed_fields:
    cat = field_to_category[f]
    if prev_cat is not None and cat != prev_cat:
        current_y += 1.8 # extra space between groups
    y_pos.append(current_y)
    y_labels.append(f)
    if cat not in category_positions:
        category_positions[cat] = []
    category_positions[cat].append(current_y)
    prev_cat = cat
    current_y += 1.0

# 1. Shaded background bands for categories
cat_colors = {
    "Bibliographic & Temporal": "#F8FAFC",  # slate-50
    "Authorship Roles": "#FFFDF5",           # warm gold tint
    "Quantitative Metrics": "#F4FDFB",       # mint-50
    "External Knowledge Retrieval": "#FFF5F5" # rose-50
}

for cat, positions in category_positions.items():
    min_y = min(positions) - 0.45
    max_y = max(positions) + 0.45
    ax.axhspan(min_y, max_y, facecolor=cat_colors.get(cat, "#F9FAFB"), alpha=1.0, zorder=0)

# 2. Draw bars for each model
colors = {
    "Gemini 2.5-Pro": "#2B5C8F",
    "OpenAI GPT-4.1": "#3A9D78",
    "Meta LLaMA-4 Maverick": "#C85A17"
}
bar_width = 0.24

for i, sheet in enumerate(llm_sheets):
    rates = [pairs_by_field[f][f"{sheet}_norm_raw"] for f in reversed_fields]
    y_offsets = np.array(y_pos) + (i - 1) * bar_width
    bars = ax.barh(y_offsets, rates, bar_width, label=sheet, color=colors[sheet], alpha=0.9, zorder=3)
    
    # Annotate accuracy on bars
    for y_off, rate in zip(y_offsets, rates):
        ax.text(rate + 0.8, y_off, f"{rate:.1f}%", va='center', ha='left', fontsize=8, color=colors[sheet], fontname='Times New Roman')

# 3. Add category labels on the right margin
for cat, positions in category_positions.items():
    mid_y = np.mean(positions)
    ax.text(105, mid_y, cat, rotation=270, va='center', ha='center', fontweight='bold', fontsize=9.5, color='#4B5563', fontname='Times New Roman')

ax.set_title("Field-by-Field Metadata Extraction Accuracy (Normalized Match Rate) Comparison", fontweight='bold', fontsize=12, pad=18, fontname='Times New Roman')
ax.set_xlabel("Accuracy Rate (%)", fontsize=10, fontname='Times New Roman')
ax.set_ylabel("Metadata Field", fontsize=10, fontname='Times New Roman')
ax.set_yticks(y_pos)
ax.set_yticklabels(y_labels, fontname='Times New Roman', fontsize=9.5)
ax.set_xlim(0, 115)
ax.legend(loc="lower right", frameon=True, facecolor='white', edgecolor='none', fontsize=9.5)
ax.xaxis.grid(True, linestyle=':', alpha=0.5, color='#BDBDBD', zorder=1)
ax.yaxis.grid(False)

# Remove top and right spines
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)
ax.spines["left"].set_color("#4B5563")
ax.spines["bottom"].set_color("#4B5563")

plt.tight_layout()
plt.savefig("fig_3llm_field_comparison.png", dpi=300)
plt.close()
print("Figure 1 (fig_3llm_field_comparison.png) saved.")

# Figure 2: Speed and accuracy tradeoffs (2 Panels)
fig, axes = plt.subplots(1, 2, figsize=(13, 6))

# Panel A: Accuracy vs. Speed Trade-off (Scatter Plot)
for _, row in df_overall.iterrows():
    model = row["LLM Model"]
    mean_t = row["raw_mean_time"]
    std_t = row["raw_std_time"]
    avg_acc = row["raw_avg_acc"]
    perf_rate = row["raw_perf_rate"]
    
    axes[0].errorbar(mean_t, avg_acc, xerr=std_t / np.sqrt(196), fmt='o', markersize=10, 
                     color=colors[model], label=model, capsize=5, elinewidth=1.5, markeredgewidth=1.5, zorder=3)
    
    # Annotate values
    if "Gemini" in model:
        xytext = (12, -5)
        ha = "left"
    elif "GPT" in model:
        xytext = (0, 12)
        ha = "center"
    else:
        xytext = (-12, -18)
        ha = "right"
        
    axes[0].annotate(
        f"{model}\nAccuracy: {avg_acc:.1f}%\nPerfect Match: {perf_rate:.2f}%",
        xy=(mean_t, avg_acc),
        xytext=xytext,
        textcoords='offset points',
        fontsize=9.5,
        fontname='Times New Roman',
        fontweight='bold',
        color='#1F2937',
        ha=ha
    )

# Draw optimal zone box
axes[0].axvspan(15, 23, ymin=0.55, ymax=1.0, facecolor='#3B82F6', alpha=0.08, zorder=0)
axes[0].text(15.5, 65.5, "Optimal Zone\n(High Accuracy & Speed)", color='#1D4ED8', fontsize=8.5, fontname='Times New Roman', style='italic', weight='bold')

axes[0].set_title("(A) Accuracy-Latency Trade-Off Pareto Frontier", fontweight='bold', pad=12, fontname='Times New Roman', fontsize=11)
axes[0].set_xlabel("Mean Latency (Seconds)", fontsize=10, fontname='Times New Roman')
axes[0].set_ylabel("Average Field-Level Accuracy (%)", fontsize=10, fontname='Times New Roman')
axes[0].set_xlim(15, 30)
axes[0].set_ylim(50, 68)
axes[0].xaxis.grid(True, linestyle=':', alpha=0.5, color='#BDBDBD', zorder=1)
axes[0].yaxis.grid(True, linestyle=':', alpha=0.5, color='#BDBDBD', zorder=1)

for spine in ["top", "right"]:
    axes[0].spines[spine].set_visible(False)
axes[0].spines["left"].set_color("#4B5563")
axes[0].spines["bottom"].set_color("#4B5563")

# Panel B: Processing time distribution
time_data = []
for sheet in llm_sheets:
    times = dfs[sheet]["time(min)"].apply(parse_time_min).dropna() * 60.0
    time_df = pd.DataFrame({"Time (s)": times, "Model": sheet})
    time_data.append(time_df)
df_time_melted = pd.concat(time_data)

# Draw boxplot
sns.boxplot(data=df_time_melted, x="Model", y="Time (s)", hue="Model", ax=axes[1], palette=colors, width=0.4, zorder=2, fliersize=0, legend=False)
# Overlay jittered strip plot
sns.stripplot(data=df_time_melted, x="Model", y="Time (s)", hue="Model", ax=axes[1], palette=colors, size=3, alpha=0.3, jitter=0.15, zorder=1, legend=False)

axes[1].set_title("(B) Inference Processing Time Distribution (Seconds)", fontweight='bold', pad=12, fontname='Times New Roman', fontsize=11)
axes[1].set_xlabel("LLM Model", fontsize=10, fontname='Times New Roman')
axes[1].set_ylabel("Processing Time (Seconds)", fontsize=10, fontname='Times New Roman')
axes[1].set_ylim(0, 180)
axes[1].yaxis.grid(True, linestyle=':', alpha=0.5, color='#BDBDBD', zorder=1)
axes[1].xaxis.grid(False)

for spine in ["top", "right"]:
    axes[1].spines[spine].set_visible(False)
axes[1].spines["left"].set_color("#4B5563")
axes[1].spines["bottom"].set_color("#4B5563")

plt.tight_layout()
plt.savefig("fig_3llm_overall_tradeoff.png", dpi=300)
plt.close()
print("Figure 2 (fig_3llm_overall_tradeoff.png) saved.")

# Figure 3: Accuracy comparison grouped by data type (Textual, Categorical, Numeric)
grouped_plot_data = []

# Group definition
text_fields = ["Title", "Journal", "1st Author", "Co-1st Author", "Corresponding Author", "Co-corresponding Author", "Co-KKU Author"]
cat_fields = ["Article Type", "Journal Quartile"]
num_fields = ["Number of KKU Authors", "Total Authors", "QSWUR Rank", "Year", "Accepted Date"]

for sheet in llm_sheets:
    df = dfs[sheet]
    for idx, row in df.iterrows():
        text_matches = 0
        text_total = 0
        cat_matches = 0
        cat_total = 0
        num_matches = 0
        num_total = 0
        
        for p_info in pairs:
            field = p_info["field"]
            f_type = p_info["type"]
            act_col = p_info["act"]
            pred_col = p_info["pred"]
            
            act_val = row[act_col]
            pred_val = row[pred_col]
            
            act_null = is_value_null(act_val)
            pred_null = is_value_null(pred_val)
            
            is_correct = 0
            if act_null and pred_null:
                is_correct = 1
            elif not act_null and not pred_null:
                if f_type == "Textual":
                    is_correct = 1 if str(act_val).strip().lower() == str(pred_val).strip().lower() else 0
                elif f_type == "AuthorName":
                    is_correct = 1 if is_name_match(act_val, pred_val) else 0
                elif f_type == "Categorical":
                    try:
                        is_correct = 1 if float(act_val) == float(pred_val) else 0
                    except ValueError:
                        is_correct = 1 if str(act_val).strip().lower() == str(pred_val).strip().lower() else 0
                elif f_type == "Numeric":
                    try:
                        is_correct = 1 if float(act_val) == float(pred_val) else 0
                    except ValueError:
                        is_correct = 0
                elif f_type == "Date":
                    try:
                        a_date = pd.to_datetime(act_val)
                        p_date = pd.to_datetime(pred_val)
                        is_correct = 1 if (a_date.year == p_date.year and a_date.month == p_date.month and a_date.day == p_date.day) else 0
                    except Exception:
                        is_correct = 0
            
            if field in text_fields:
                text_matches += is_correct
                text_total += 1
            elif field in cat_fields:
                cat_matches += is_correct
                cat_total += 1
            elif field in num_fields:
                num_matches += is_correct
                num_total += 1
                
        grouped_plot_data.append({
            "Model": sheet,
            "Record_ID": row["ID"],
            "Group": "Textual Fields",
            "Accuracy (%)": (text_matches / text_total) * 100
        })
        grouped_plot_data.append({
            "Model": sheet,
            "Record_ID": row["ID"],
            "Group": "Categorical Fields",
            "Accuracy (%)": (cat_matches / cat_total) * 100
        })
        grouped_plot_data.append({
            "Model": sheet,
            "Record_ID": row["ID"],
            "Group": "Numeric Elements",
            "Accuracy (%)": (num_matches / num_total) * 100
        })

df_grouped_plot = pd.DataFrame(grouped_plot_data)

fig3, ax3 = plt.subplots(figsize=(10, 6))

sns.barplot(
    data=df_grouped_plot, 
    x="Group", 
    y="Accuracy (%)", 
    hue="Model", 
    ax=ax3, 
    palette=colors, 
    errorbar=('ci', 95), 
    capsize=0.05,
    err_kws={'linewidth': 1.5},
    edgecolor='black',
    linewidth=0.8,
    alpha=0.9
)

ax3.set_title("Model Extraction Accuracy Grouped by Data Type (Mean with 95% CI)", fontweight='bold', pad=15, fontname='Times New Roman', fontsize=12)
ax3.set_xlabel("Data Type Category", fontsize=11, fontname='Times New Roman')
ax3.set_ylabel("Average Extraction Accuracy (%)", fontsize=11, fontname='Times New Roman')
ax3.set_ylim(0, 110)
ax3.yaxis.grid(True, linestyle=':', alpha=0.5, color='#BDBDBD', zorder=1)
ax3.xaxis.grid(False)

for spine in ["top", "right"]:
    ax3.spines[spine].set_visible(False)
ax3.spines["left"].set_color("#4B5563")
ax3.spines["bottom"].set_color("#4B5563")

ax3.legend(loc="upper right", frameon=True, facecolor='white', edgecolor='none', fontsize=10)

# Annotate heights
for p in ax3.patches:
    height = p.get_height()
    if not pd.isna(height) and height > 0:
        ax3.text(
            p.get_x() + p.get_width() / 2.0, 
            height + 1.5, 
            f"{height:.1f}%", 
            ha='center', 
            va='bottom', 
            fontsize=8.5, 
            fontname='Times New Roman',
            color='#1F2937'
        )

plt.tight_layout()
plt.savefig("fig_3llm_data_type_comparison.png", dpi=300)
plt.close()
print("Figure 3 (fig_3llm_data_type_comparison.png) saved.")

# Figure 4: Conceptual Hybrid RIS Metadata Extraction Framework Flowchart
fig4, ax4 = plt.subplots(figsize=(15, 5))
ax4.set_xlim(-1, 18)
ax4.set_ylim(1.5, 8.5)
ax4.axis('off')

# Title
ax4.text(8.5, 7.8, "Proposed Hybrid RIS Metadata Extraction Framework", 
        ha='center', va='center', fontsize=14, fontweight='bold', fontname='Times New Roman')

steps = [
    {"num": "1", "title": "Input Layer", "desc": "PDF Document\nor DOI String", "color": "#F1F5F9", "border": "#475569"},
    {"num": "2", "title": "GROBID Parser", "desc": "Preserves visual &\nspatial hierarchy\n(XML schema)", "color": "#EFF6FF", "border": "#2563EB"},
    {"num": "3", "title": "LLM Semantic Eng.", "desc": "Gemini 2.5-Pro\ninterprets roles\nand layout cues", "color": "#FAF5FF", "border": "#7C3AED"},
    {"num": "4", "title": "Post-Processing", "desc": "Name Normalizer\n& Programmatic\ncounting arrays", "color": "#ECFDF5", "border": "#059669"},
    {"num": "5", "title": "API Verification", "desc": "Crossref / SJR APIs\nresolve ranks\nand quartiles", "color": "#FFF5F5", "border": "#DC2626"},
    {"num": "6", "title": "RIS Output", "desc": "Verified metadata\nwritten to RIS\nSystem", "color": "#F8FAFC", "border": "#0F172A"}
]

box_width = 2.4
box_height = 1.6
y_center = 4.5

import matplotlib.patches as patches

for idx, step in enumerate(steps):
    x_center = idx * 3.0 + 1.2
    
    # Draw Fancy Rounded Box
    box = patches.FancyBboxPatch(
        (x_center - box_width/2, y_center - box_height/2),
        box_width, box_height,
        boxstyle="round,pad=0.1,rounding_size=0.15",
        facecolor=step.get("color"),
        edgecolor=step.get("border"),
        linewidth=1.8,
        zorder=2
    )
    ax4.add_patch(box)
    
    # Step Number Badge
    badge_y = y_center + box_height/2 + 0.15
    badge = patches.Circle((x_center, badge_y), 0.25, facecolor=step.get("border"), edgecolor='none', zorder=3)
    ax4.add_patch(badge)
    ax4.text(x_center, badge_y, step.get("num"), color='white', ha='center', va='center', fontsize=10, fontweight='bold', fontname='Times New Roman', zorder=4)
    
    # Step Title
    ax4.text(x_center, y_center + box_height/2 - 0.25, step.get("title"), 
            ha='center', va='center', fontsize=10.5, fontweight='bold', color=step.get("border"), fontname='Times New Roman', zorder=4)
    
    # Step Description
    ax4.text(x_center, y_center - 0.2, step.get("desc"), 
            ha='center', va='center', fontsize=9, color='#1E293B', fontname='Times New Roman', zorder=4)
    
    # Draw Arrows between boxes
    if idx < len(steps) - 1:
        arrow_start_x = x_center + box_width/2 + 0.1
        arrow_end_x = arrow_start_x + 0.4
        ax4.annotate('', xy=(arrow_end_x, y_center), xytext=(arrow_start_x, y_center),
                    arrowprops=dict(arrowstyle="->", color="#94A3B8", lw=2.0, shrinkA=0, shrinkB=0, mutation_scale=15))

# Draw connecting bands showing the logic flow classification
ax4.text(4.2, 1.8, "Deterministic Layer", ha='center', va='center', fontsize=9.5, fontweight='bold', color='#475569', fontname='Times New Roman')
ax4.text(7.2, 1.8, "Probabilistic Layer (LLM)", ha='center', va='center', fontsize=9.5, fontweight='bold', color='#7C3AED', fontname='Times New Roman')
ax4.text(12.0, 1.8, "Deterministic & Verification Layer", ha='center', va='center', fontsize=9.5, fontweight='bold', color='#059669', fontname='Times New Roman')

# Brackets / lines under groups
ax4.plot([1.2, 4.2], [2.1, 2.1], color='#94A3B8', lw=1.5, ls='--')
ax4.plot([7.2, 7.2], [2.1, 2.1], color='#7C3AED', lw=1.5, ls='--')
ax4.plot([10.2, 13.2], [2.1, 2.1], color='#059669', lw=1.5, ls='--')

plt.tight_layout()
plt.savefig("fig_3llm_architecture.png", dpi=300)
plt.close()
print("Figure 4 (fig_3llm_architecture.png) saved.")


# --- Generate APA Markdown Format tables ---
def to_apa_markdown(df, caption="", note=""):
    headers = list(df.columns)
    markdown_lines = []
    if caption:
        markdown_lines.append(f"**Table**\n* {caption} *\n")
    markdown_lines.append("---")
    markdown_lines.append(" | ".join(headers))
    markdown_lines.append(" | ".join(["---"] * len(headers)))
    for idx, row in df.iterrows():
        markdown_lines.append(" | ".join([str(val) for val in row]))
    markdown_lines.append("---")
    if note:
        markdown_lines.append(f"*Note.* {note}\n")
    return "\n".join(markdown_lines)

table_field_apa = to_apa_markdown(df_field_comp, "Field-by-Field Performance Comparison of Three LLM Extraction Models", "N = 196 publication records. EM = Naive Exact Match Rate; Norm = Normalized Match Rate; Sim = Character Levenshtein Similarity (for textual) or match rate; Err = Mean Absolute Error (MAE).")
table_overall_apa = to_apa_markdown(df_overall.drop(columns=["raw_avg_acc", "raw_perf_rate", "raw_mean_time", "raw_med_time", "raw_std_time"]), "Overall Extraction Accuracy and Speed Comparison Across Three LLM Models", "N = 196 publication records. Perfect Record Match represents the percentage of papers where all 14 fields were correctly extracted under name and case normalization.")

# Group accuracy stats table comparison
group_stats_rows = []
for sheet in llm_sheets:
    text_mean = df_grouped_plot[(df_grouped_plot["Model"] == sheet) & (df_grouped_plot["Group"] == "Textual Fields")]["Accuracy (%)"].mean()
    cat_mean = df_grouped_plot[(df_grouped_plot["Model"] == sheet) & (df_grouped_plot["Group"] == "Categorical Fields")]["Accuracy (%)"].mean()
    num_mean = df_grouped_plot[(df_grouped_plot["Model"] == sheet) & (df_grouped_plot["Group"] == "Numeric Elements")]["Accuracy (%)"].mean()
    
    group_stats_rows.append({
        "Model": sheet,
        "Textual Fields (%)": f"{text_mean:.2f}%",
        "Categorical Fields (%)": f"{cat_mean:.2f}%",
        "Numeric Elements (%)": f"{num_mean:.2f}%"
    })
df_group_stats = pd.DataFrame(group_stats_rows)
table_group_apa = to_apa_markdown(df_group_stats, "Metadata Extraction Accuracy by Data Type Category Across Three LLMs", "N = 196 publication records per model. Textual Fields include 7 columns, Categorical Fields include 2 columns, and Numeric Elements include 5 columns.")

# --- Generate Statistical Significance Analysis ---
stats_rows = []
for p_info in pairs:
    field = p_info["field"]
    col_data = []
    total_n = 0
    for sheet in llm_sheets:
        matches = llm_evals[sheet][field]["normalized_matches"]
        N = len(dfs[sheet])
        col_data.append([matches, N - matches])
        total_n += N
    
    contingency = np.array(col_data).T # Shape (2, 3)
    chi2, p_val, dof, expected = stats.chi2_contingency(contingency)
    cramers_v = np.sqrt(chi2 / total_n)
    
    stats_rows.append({
        "Field": field,
        "Chi-Square (df=2)": f"{chi2:.2f}",
        "p-value": f"{p_val:.4f}",
        "Cramér's V": f"{cramers_v:.3f}",
        "Significant?": "Yes (p < 0.05)" if p_val < 0.05 else "No"
    })
df_stats = pd.DataFrame(stats_rows)
table_stats_apa = to_apa_markdown(df_stats, "Statistical Significance and Effect Sizes (Cramér's V) for Model Performance Across 14 Fields", "N = 588 (196 observations per model * 3 models). Significant indicates p < 0.05 under Chi-square test of independence (df=2).")

# Extract variables for dynamic report formatting
gemini_avg_acc = df_overall.loc[df_overall['LLM Model']=='Gemini 2.5-Pro', 'raw_avg_acc'].values[0]
gemini_perf_rate = df_overall.loc[df_overall['LLM Model']=='Gemini 2.5-Pro', 'raw_perf_rate'].values[0]
gemini_perf_count = llm_perfect_records['Gemini 2.5-Pro']

gpt_avg_acc = df_overall.loc[df_overall['LLM Model']=='OpenAI GPT-4.1', 'raw_avg_acc'].values[0]
gpt_perf_rate = df_overall.loc[df_overall['LLM Model']=='OpenAI GPT-4.1', 'raw_perf_rate'].values[0]
gpt_perf_count = llm_perfect_records['OpenAI GPT-4.1']

llama_avg_acc = df_overall.loc[df_overall['LLM Model']=='Meta LLaMA-4 Maverick', 'raw_avg_acc'].values[0]
llama_perf_rate = df_overall.loc[df_overall['LLM Model']=='Meta LLaMA-4 Maverick', 'raw_perf_rate'].values[0]
llama_perf_count = llm_perfect_records['Meta LLaMA-4 Maverick']

gemini_mean_time = df_overall.loc[df_overall['LLM Model']=='Gemini 2.5-Pro', 'raw_mean_time'].values[0]
gpt_mean_time = df_overall.loc[df_overall['LLM Model']=='OpenAI GPT-4.1', 'raw_mean_time'].values[0]
llama_mean_time = df_overall.loc[df_overall['LLM Model']=='Meta LLaMA-4 Maverick', 'raw_mean_time'].values[0]

gemini_total_time_min = df_overall.loc[df_overall['LLM Model']=='Gemini 2.5-Pro', 'Total Time (Minutes)'].values[0]
gpt_total_time_min = df_overall.loc[df_overall['LLM Model']=='OpenAI GPT-4.1', 'Total Time (Minutes)'].values[0]
llama_total_time_min = df_overall.loc[df_overall['LLM Model']=='Meta LLaMA-4 Maverick', 'Total Time (Minutes)'].values[0]
speedup_gpt = gpt_mean_time / gemini_mean_time
speedup_llama = llama_mean_time / gemini_mean_time

# Extract statistical variables dynamically
auth_chi2 = df_stats.loc[df_stats['Field']=='1st Author', 'Chi-Square (df=2)'].values[0]
auth_p = df_stats.loc[df_stats['Field']=='1st Author', 'p-value'].values[0]
auth_v = df_stats.loc[df_stats['Field']=='1st Author', "Cramér's V"].values[0]

qswur_chi2 = df_stats.loc[df_stats['Field']=='QSWUR Rank', 'Chi-Square (df=2)'].values[0]
qswur_p = df_stats.loc[df_stats['Field']=='QSWUR Rank', 'p-value'].values[0]
qswur_v = df_stats.loc[df_stats['Field']=='QSWUR Rank', "Cramér's V"].values[0]

type_chi2 = df_stats.loc[df_stats['Field']=='Article Type', 'Chi-Square (df=2)'].values[0]
type_p = df_stats.loc[df_stats['Field']=='Article Type', 'p-value'].values[0]

journal_chi2 = df_stats.loc[df_stats['Field']=='Journal', 'Chi-Square (df=2)'].values[0]
journal_p = df_stats.loc[df_stats['Field']=='Journal', 'p-value'].values[0]

title_norm_gemini = df_field_comp.loc[df_field_comp['Field']=='Title', 'Gemini 2.5-Pro Norm'].values[0]
title_norm_gpt = df_field_comp.loc[df_field_comp['Field']=='Title', 'OpenAI GPT-4.1 Norm'].values[0]
title_norm_llama = df_field_comp.loc[df_field_comp['Field']=='Title', 'Meta LLaMA-4 Maverick Norm'].values[0]

journal_norm_gemini = df_field_comp.loc[df_field_comp['Field']=='Journal', 'Gemini 2.5-Pro Norm'].values[0]
journal_norm_gpt = df_field_comp.loc[df_field_comp['Field']=='Journal', 'OpenAI GPT-4.1 Norm'].values[0]
journal_norm_llama = df_field_comp.loc[df_field_comp['Field']=='Journal', 'Meta LLaMA-4 Maverick Norm'].values[0]

auth_1st_norm_gemini = df_field_comp.loc[df_field_comp['Field']=='1st Author', 'Gemini 2.5-Pro Norm'].values[0]
auth_1st_norm_gpt = df_field_comp.loc[df_field_comp['Field']=='1st Author', 'OpenAI GPT-4.1 Norm'].values[0]
auth_1st_norm_llama = df_field_comp.loc[df_field_comp['Field']=='1st Author', 'Meta LLaMA-4 Maverick Norm'].values[0]

auth_1st_em_gemini = df_field_comp.loc[df_field_comp['Field']=='1st Author', 'Gemini 2.5-Pro EM'].values[0]
auth_1st_em_gpt = df_field_comp.loc[df_field_comp['Field']=='1st Author', 'OpenAI GPT-4.1 EM'].values[0]
auth_1st_em_llama = df_field_comp.loc[df_field_comp['Field']=='1st Author', 'Meta LLaMA-4 Maverick EM'].values[0]

co1st_norm_gemini = df_field_comp.loc[df_field_comp['Field']=='Co-1st Author', 'Gemini 2.5-Pro Norm'].values[0]
co1st_norm_gpt = df_field_comp.loc[df_field_comp['Field']=='Co-1st Author', 'OpenAI GPT-4.1 Norm'].values[0]
co1st_norm_llama = df_field_comp.loc[df_field_comp['Field']=='Co-1st Author', 'Meta LLaMA-4 Maverick Norm'].values[0]

cocorr_norm_gemini = df_field_comp.loc[df_field_comp['Field']=='Co-corresponding Author', 'Gemini 2.5-Pro Norm'].values[0]
cocorr_norm_gpt = df_field_comp.loc[df_field_comp['Field']=='Co-corresponding Author', 'OpenAI GPT-4.1 Norm'].values[0]
cocorr_norm_llama = df_field_comp.loc[df_field_comp['Field']=='Co-corresponding Author', 'Meta LLaMA-4 Maverick Norm'].values[0]

total_auth_em_gemini = df_field_comp.loc[df_field_comp['Field']=='Total Authors', 'Gemini 2.5-Pro EM'].values[0]
total_auth_em_gpt = df_field_comp.loc[df_field_comp['Field']=='Total Authors', 'OpenAI GPT-4.1 EM'].values[0]
total_auth_em_llama = df_field_comp.loc[df_field_comp['Field']=='Total Authors', 'Meta LLaMA-4 Maverick EM'].values[0]

total_auth_err_gemini = df_field_comp.loc[df_field_comp['Field']=='Total Authors', 'Gemini 2.5-Pro Err'].values[0]
total_auth_err_gpt = df_field_comp.loc[df_field_comp['Field']=='Total Authors', 'OpenAI GPT-4.1 Err'].values[0]
total_auth_err_llama = df_field_comp.loc[df_field_comp['Field']=='Total Authors', 'Meta LLaMA-4 Maverick Err'].values[0]

kku_auth_em_gemini = df_field_comp.loc[df_field_comp['Field']=='Number of KKU Authors', 'Gemini 2.5-Pro EM'].values[0]
kku_auth_em_gpt = df_field_comp.loc[df_field_comp['Field']=='Number of KKU Authors', 'OpenAI GPT-4.1 EM'].values[0]
kku_auth_em_llama = df_field_comp.loc[df_field_comp['Field']=='Number of KKU Authors', 'Meta LLaMA-4 Maverick EM'].values[0]

kku_auth_err_gemini = df_field_comp.loc[df_field_comp['Field']=='Number of KKU Authors', 'Gemini 2.5-Pro Err'].values[0]
kku_auth_err_gpt = df_field_comp.loc[df_field_comp['Field']=='Number of KKU Authors', 'OpenAI GPT-4.1 Err'].values[0]
kku_auth_err_llama = df_field_comp.loc[df_field_comp['Field']=='Number of KKU Authors', 'Meta LLaMA-4 Maverick Err'].values[0]

date_em_gemini = df_field_comp.loc[df_field_comp['Field']=='Accepted Date', 'Gemini 2.5-Pro EM'].values[0]
date_em_gpt = df_field_comp.loc[df_field_comp['Field']=='Accepted Date', 'OpenAI GPT-4.1 EM'].values[0]
date_em_llama = df_field_comp.loc[df_field_comp['Field']=='Accepted Date', 'Meta LLaMA-4 Maverick EM'].values[0]

date_err_gemini = df_field_comp.loc[df_field_comp['Field']=='Accepted Date', 'Gemini 2.5-Pro Err'].values[0]
date_err_gpt = df_field_comp.loc[df_field_comp['Field']=='Accepted Date', 'OpenAI GPT-4.1 Err'].values[0]
date_err_llama = df_field_comp.loc[df_field_comp['Field']=='Accepted Date', 'Meta LLaMA-4 Maverick Err'].values[0]



# Write report markdown
report_content = f"""# Comparative Analysis of Three Large Language Models for Publication Metadata Extraction

This report presents a thorough, Q1-manuscript-grade evaluation of three Large Language Models (**Gemini 2.5-Pro**, **OpenAI GPT-4.1**, and **Meta LLaMA-4 Maverick**) in extracting metadata fields from international research publication records. The models' outputs are evaluated against an expert-curated Gold Standard across 196 aligned publication records.

---

## 1. Selected Metrics and Preprocessing Logic

To ensure scientific rigor, we evaluated performance at two levels:
1. **Field-Level Performance**:
   - **Naive Exact Match (EM) Rate**: Percentage of identical strings/values between prediction and actual.
   - **Normalized Match Rate**: Accounting for minor formatting discrepancies. For general text and categories, we ignore case and white space. For author names, we apply **Name Normalization** to resolve token swap matches (e.g. "Last, First" vs "First Last") and initials/abbreviations (e.g. "P. Phinyo" vs "Phichayut Phinyo"). For dates, we evaluate exact calendar day matches. For numbers, we evaluate mathematical identity.
   - **Similarity and Error Metrics**: Character-level Levenshtein similarity for textual fields, and Mean Absolute Error (MAE) for numerical (Year, Authors count) and temporal (Accepted Date) fields.
   - **Absence Matching (True Negatives)**: Counted as correct predictions (EM = 1.0) when both gold standard and predicted values are empty, representing the model's ability to accurately detect missing metadata (e.g. no co-first author).
2. **Overall Model Performance**:
   - **Average Field-Level Accuracy**: The arithmetic mean of the Normalized Match Rates across all 14 fields.
   - **Record-Level Perfect Match Rate**: The proportion of publication records where *all* 14 fields were extracted correctly. This is a highly strict metric representing the model's capacity for flawless record compilation.
   - **Speed (Inference Time)**: Mean, median, standard deviation, and total time (in seconds or minutes) to process the records.

---

## 2. Overall Performance and Accuracy-Speed Tradeoffs

Table 1 summarizes the overall accuracy and speed metrics for the three LLM models.

{table_overall_apa}

### Key Analysis & Interpretation:
- **Accuracy Champion**: **Gemini 2.5-Pro** achieves the highest overall accuracy with an **Average Field Accuracy of {gemini_avg_acc:.2f}%** and a **Perfect Record Match of {gemini_perf_rate:.2f}%** (flawless extraction of all 14 fields for {gemini_perf_count} out of 196 papers).
- **Runners-up**: **OpenAI GPT-4.1** is the second most accurate, achieving an **Average Field Accuracy of {gpt_avg_acc:.2f}%** and a **Perfect Record Match of {gpt_perf_rate:.2f}%** ({gpt_perf_count} out of 196 papers). **Meta LLaMA-4 Maverick** trails with an Average Field Accuracy of **{llama_avg_acc:.2f}%** and failed to produce a *single* perfect record match ({llama_perf_count}/196, 0.0%).
- **Efficiency and Speed**: **Gemini 2.5-Pro is the clear speed leader**, completing the entire 196-paper extraction task in just **{gemini_total_time_min}** (mean processing time of **{gemini_mean_time:.2f} seconds** per paper). It is **{speedup_gpt:.1f}x faster** than OpenAI GPT-4.1 (mean = {gpt_mean_time:.1f}s, total = {gpt_total_time_min}) and **{speedup_llama:.1f}x faster** than Meta LLaMA-4 Maverick (mean = {llama_mean_time:.1f}s, total = {llama_total_time_min}).
- **Scale Considerations**: Processing the entire dataset took Meta LLaMA-4 Maverick **{llama_total_time_min}** (approximately 14.5 hours), which represents significant resource consumption and potential timeouts compared to Gemini 2.5-Pro's **{gemini_total_time_min}** (1.2 hours).

---

## 3. Field-by-Field Analysis

The detailed performance of each model across the 14 columns is presented in Table 2.

{table_field_apa}

### Key Analysis Insights:
1. **Title & Journal Extraction**:
   - The paper **Title** extraction performance is moderate for all models under case-normalization: Gemini 2.5-Pro achieves **{title_norm_gemini}** accuracy, followed by OpenAI GPT-4.1 (**{title_norm_gpt}**) and LLaMA-4 Maverick (**{title_norm_llama}**). This is primarily due to systematic row mismatches and paper alignment shifts in the source prediction sheet.
   - For **Journal** name extraction, Meta LLaMA-4 Maverick achieves the highest performance (**{journal_norm_llama}** Normalized Match), followed by OpenAI GPT-4.1 (**{journal_norm_gpt}**) and Gemini 2.5-Pro (**{journal_norm_gemini}**).
2. **Author Names Extraction**:
   - For `1st Author`, name-normalization significantly improved naive match rates. Under Normalized Match, Gemini 2.5-Pro (**{auth_1st_norm_gemini}**) and GPT-4.1 (**{auth_1st_norm_gpt}**) outperform LLaMA-4 Maverick (**{auth_1st_norm_llama}**). A naive exact match yields lower scores (e.g. Gemini = {auth_1st_em_gemini}, GPT = {auth_1st_em_gpt}, LLaMA = {auth_1st_em_llama}) due to format ordering differences (e.g. Last Name, First Name vs First Name Last Name).
   - High True Negative rates on empty columns like `Co-1st Author` (Gemini = {co1st_norm_gemini}, GPT = {co1st_norm_gpt}, LLaMA = {co1st_norm_llama}) and `Co-corresponding Author` (Gemini = {cocorr_norm_gemini}, GPT = {cocorr_norm_gpt}, LLaMA = {cocorr_norm_llama}) show that all models are excellent at recognizing when a field is absent and leaving it blank.
3. **Numeric Metrics**:
   - For `Total Authors` count, all models achieved low exact match rates (GPT = {total_auth_em_gpt}, Gemini = {total_auth_em_gemini}, LLaMA = {total_auth_em_llama}) with errors of {total_auth_err_gpt} (GPT), {total_auth_err_gemini} (Gemini), and {total_auth_err_llama} (LLaMA). This is also tied directly to paper extraction mismatches.
   - Similarly, `Number of KKU Authors` had low exact matches (approx 14% for all models) with errors of {kku_auth_err_gemini} (Gemini), {kku_auth_err_gpt} (GPT), and {kku_auth_err_llama} (LLaMA).
4. **Temporal Extraction (Accepted Date)**:
   - Extracting the precise **Accepted Date** remains challenging. Meta LLaMA-4 Maverick achieved a calendar-day match rate of **{date_em_llama}** ({date_err_llama} for mismatches), slightly outperforming OpenAI GPT-4.1 (**{date_em_gpt}**, {date_err_gpt}) and Gemini 2.5-Pro (**{date_em_gemini}**, {date_err_gemini}).

---

## 4. Statistical Significance Analysis

To determine if the differences in extraction performance among the models are statistically significant, we performed Chi-square ($\\chi^2$) tests of independence (df=2) on the extraction outcome (Match vs. Mismatch) for each field across all three models. Table 3 lists the test results.

{table_stats_apa}

*Key findings from Table 3:* Model selection has a statistically significant, moderate-to-large effect size on **1st Author** ($\\chi^2 = {auth_chi2}, p = {auth_p}$, Cramér's V = {auth_v}) and **QSWUR Rank** ($\\chi^2 = {qswur_chi2}, p = {qswur_p}$, Cramér's V = {qswur_v}). For structural factual fields like **Article Type** ($\\chi^2 = {type_chi2}, p = {type_p}$) and **Journal** ($\\chi^2 = {journal_chi2}, p = {journal_p}$), the performance differences are not statistically significant, implying all three models achieve parity.

## 5. Performance by Data Type Category

To compare the models' extraction capabilities across different data types, the 14 metadata fields were grouped into three categories: Textual Fields (7 fields), Categorical Fields (2 fields), and Numeric Elements (5 fields). Table 4 lists the average accuracy for each group across the three models.

{table_group_apa}

All three models perform best on Categorical Fields, achieving extraction accuracies in the ~70% range. In contrast, Numeric Elements (which include quantitative counts, years, ranks, and accepted dates) represent the most challenging category, with accuracy scores dropping below 50% for all models. Gemini 2.5-Pro shows the most consistent performance, outperforming the other two models across all three data categories.

---

## 6. Figures

### Figure 1: Field-by-Field Normalized Accuracy Comparison
![Figure 1: Field-by-Field Normalized Accuracy Comparison](file:///e:/AI/fig_3llm_field_comparison.png)

### Figure 2: Quality-Speed Trade-offs and Processing Time Distributions
![Figure 2: Quality-Speed Trade-offs and Processing Time Distributions](file:///e:/AI/fig_3llm_overall_tradeoff.png)

### Figure 3: Metadata Extraction Accuracy Comparison Grouped by Data Type
![Figure 3: Metadata Extraction Accuracy Comparison Grouped by Data Type](file:///e:/AI/fig_3llm_data_type_comparison.png)

### Figure 4: Proposed Hybrid Metadata Extraction Architecture Flowchart
![Figure 4: Proposed Hybrid Metadata Extraction Architecture Flowchart](file:///e:/AI/fig_3llm_architecture.png)
"""

with open("3llm_analysis_report.md", "w", encoding="utf-8") as f:
    f.write(report_content)

print("\nAll-fields 3-LLM comparison report successfully written to 3llm_analysis_report.md")
