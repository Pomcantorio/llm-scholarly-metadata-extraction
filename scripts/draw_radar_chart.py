import matplotlib.pyplot as plt
import numpy as np

# Set Font family to Times New Roman for academic publication style
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif', 'Liberation Serif', 'serif']

# Data configuration (All 14 variables)
labels = [
    'Title', 'Article Type', 'Journal Name', 'Accepted Date', 'Published Year',
    '1st Author', 'Co-1st Author', 'Corresponding', 'Co-Corresponding', 
    'No. KKU Auth', 'No. Total Auth', 'QSWUR Rank', 'Journal Quartile'
]

# We will use the normalized accuracies (exact for numeric/categorical, normalized for textual/names)
gemini_scores = [53.06, 89.80, 80.61, 51.02, 92.35, 51.53, 95.41, 46.43, 89.29, 14.80, 14.80, 70.92, 52.55]
openai_scores = [44.90, 88.27, 82.14, 53.57, 88.78, 48.98, 96.94, 42.86, 90.82, 14.80, 17.35, 65.82, 50.51]
metaai_scores = [43.88, 89.29, 81.12, 54.59, 85.71, 22.45, 92.35, 47.45, 85.20, 14.29, 17.86, 50.51, 50.00]

num_vars = len(labels)

# Compute angle for each axis
angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()

# The radar chart is circular, so we need to "close the loop" by appending the start value to the end
labels += [labels[0]]
angles += [angles[0]]
gemini_scores += [gemini_scores[0]]
openai_scores += [openai_scores[0]]
metaai_scores += [metaai_scores[0]]

# Plotting Radar Chart
fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True), dpi=300)

# Rotate plot to have Title at the top
ax.set_theta_offset(np.pi / 2)
ax.set_theta_direction(-1)

# Draw one axe per variable + add labels
plt.xticks(angles[:-1], labels[:-1], color='#374151', fontsize=14, fontweight='bold', fontname='Times New Roman')

# Draw ylabels (Grid circles)
ax.set_rlabel_position(0)
plt.yticks([20, 40, 60, 80, 100], ["20%", "40%", "60%", "80%", "100%"], color="#4B5563", fontsize=12, fontname='Times New Roman')
plt.ylim(0, 110)

# Colors and Plot lines + fill areas
# Gemini (Deep Slate Blue)
ax.plot(angles, gemini_scores, color="#2B5C8F", linewidth=2.5, linestyle='solid', label="Gemini")
ax.fill(angles, gemini_scores, color="#2B5C8F", alpha=0.15)

# OpenAI (Emerald Green)
ax.plot(angles, openai_scores, color="#3A9D78", linewidth=2.5, linestyle='solid', label="OpenAI")
ax.fill(angles, openai_scores, color="#3A9D78", alpha=0.12)

# Meta AI (Warm Rust/Orange)
ax.plot(angles, metaai_scores, color="#C85A17", linewidth=2.5, linestyle='solid', label="Meta AI")
ax.fill(angles, metaai_scores, color="#C85A17", alpha=0.10)

# Styling grid lines and polar layout
ax.grid(color="#CCCCCC", linestyle='--', linewidth=0.85)
ax.spines['polar'].set_color("#4B5563")
ax.spines['polar'].set_linewidth(1.0)

# Add Legend
plt.legend(loc='upper right', bbox_to_anchor=(1.20, 1.05), frameon=True, facecolor='white', edgecolor='#9CA3AF', fontsize=14)

# Set Title (Removed as requested by user)
# plt.title("Comparative Performance Profile of LLMs Across Metadata Variables", 
#           fontsize=17, fontweight='bold', fontname='Times New Roman', pad=30, color="#111827")

plt.tight_layout()

# Save image
output_path = "e:/AI/fig_radar_performance_comparison.png"
plt.savefig(output_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"Radar Chart saved successfully at {output_path}")
