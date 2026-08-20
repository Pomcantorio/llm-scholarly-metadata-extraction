import matplotlib.pyplot as plt

# Set Font family to Times New Roman for academic publication style
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif', 'Liberation Serif', 'serif']

# Data configuration
models = ["Gemini 2.5-Pro", "OpenAI GPT-4.1", "Meta LLaMA-4 Maverick"]
accuracies = [61.11, 56.87, 55.93]  # Overall field accuracy
latencies = [21.96, 25.39, 26.71]      # Mean latency in seconds
perfect_rates = [3.57, 1.02, 0.00]  # Perfect record rate (%)

# Colors
colors = {
    "Gemini 2.5-Pro": "#2B5C8F",   # Slate Blue
    "OpenAI GPT-4.1": "#3A9D78",   # Emerald Green
    "Meta LLaMA-4 Maverick": "#C85A17"   # Warm Rust/Orange
}

fig, ax = plt.subplots(figsize=(7, 5.5), dpi=300)

# Plot each model as a scatter point with size representing perfect record rate
# To make 0.0% visible, we add a baseline size
sizes = [r * 150 + 100 for r in perfect_rates]

for i, model in enumerate(models):
    ax.scatter(latencies[i], accuracies[i], s=sizes[i], color=colors[model], 
               label=f"{model} (Perfect Row: {perfect_rates[i]:.2f}%)", 
               alpha=0.85, edgecolor='black', linewidth=1.0)
    
    # Annotate model names
    # Adjust annotation offset to avoid overlapping
    offset = (12, -4) if model == "Meta LLaMA-4 Maverick" else (12, -2)
    if model == "Gemini 2.5-Pro":
        offset = (-12, 10)
    
    ax.annotate(model, (latencies[i], accuracies[i]), 
                textcoords="offset points", xytext=offset, 
                ha='center' if model == "Gemini 2.5-Pro" else 'left', 
                va='bottom', fontsize=13.5, fontname='Times New Roman', fontweight='bold')

# Axis labels and title
ax.set_xlabel("Mean Latency per Paper (Seconds)", fontsize=16, fontweight='bold', fontname='Times New Roman', labelpad=10)
ax.set_ylabel("Average Field Extraction Accuracy (%)", fontsize=16, fontweight='bold', fontname='Times New Roman', labelpad=10)
# ax.set_title("Computational Efficiency vs. Extraction Accuracy Trade-off", fontsize=16, fontweight='bold', fontname='Times New Roman', pad=20)

# Grid and styling
ax.grid(True, linestyle='--', alpha=0.5, color='#BDBDBD')
ax.set_axisbelow(True)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)
ax.spines["left"].set_color("#4B5563")
ax.spines["bottom"].set_color("#4B5563")

# Set limits to give some breathing room
ax.set_xlim(15, 30)
ax.set_ylim(54, 66)

# Legend (using custom handles to represent size)
legend = ax.legend(loc='upper left', frameon=True, facecolor='white', edgecolor='#E5E7EB', fontsize=13)
legend.get_frame().set_alpha(0.9)

plt.tight_layout()

# Save image
output_path = "e:/AI/fig_latency_tradeoff.png"
plt.savefig(output_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"Latency Trade-off Chart saved successfully at {output_path}")
