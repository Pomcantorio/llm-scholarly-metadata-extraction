import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.patheffects as patheffects
import numpy as np

# Set Font family to Times New Roman
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif', 'Liberation Serif', 'serif']

# Common shadow effect for 3D depth
shadow_effect = patheffects.withSimplePatchShadow(offset=(2.5, -2.5), shadow_rgbFace='#b0bec5', alpha=0.5)

def draw_rect(ax, x, y, w, h, text, bg_color="#e8f0fe", border_color="#1a73e8", rx=0.08):
    # Shadow layer
    shadow = patches.FancyBboxPatch(
        (x + rx + 0.03, y + rx - 0.03), w - 2*rx, h - 2*rx,
        boxstyle=f"round,pad={rx}",
        facecolor='none', edgecolor='none', path_effects=[shadow_effect]
    )
    ax.add_patch(shadow)
    
    # Rounded box layer
    rect = patches.FancyBboxPatch(
        (x + rx, y + rx), w - 2*rx, h - 2*rx,
        boxstyle=f"round,pad={rx}",
        facecolor=bg_color, edgecolor=border_color, linewidth=1.5
    )
    ax.add_patch(rect)
    
    # Add text
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=9.5, color="#212121", fontweight='bold', multialignment='center')

def draw_cylinder(ax, x, y, w, h, text, bg_color="#fff8e1", border_color="#f57c00"):
    # Shadow layer (uses a simple rounded rect approximation for shadow shape)
    shadow = patches.FancyBboxPatch(
        (x + 0.03, y - 0.03), w, h,
        boxstyle="round,pad=0.05",
        facecolor='none', edgecolor='none', path_effects=[shadow_effect]
    )
    ax.add_patch(shadow)
    
    # Main body fill
    body = patches.Rectangle((x, y + h/6), w, 4*h/6, facecolor=bg_color, edgecolor='none')
    ax.add_patch(body)
    
    # Bottom fill
    bottom_fill = patches.Ellipse((x + w/2, y + h/6), w, h/3, facecolor=bg_color, edgecolor='none')
    ax.add_patch(bottom_fill)
    
    # Outlines
    ax.plot([x, x], [y + h/6, y + 5*h/6], color=border_color, linewidth=1.5)
    ax.plot([x + w, x + w], [y + h/6, y + 5*h/6], color=border_color, linewidth=1.5)
    
    # Top ellipse
    top = patches.Ellipse((x + w/2, y + 5*h/6), w, h/3, facecolor=bg_color, edgecolor=border_color, linewidth=1.5)
    ax.add_patch(top)
    
    # Bottom ellipse arc
    bottom_arc = patches.Arc((x + w/2, y + h/6), w, h/3, theta1=180, theta2=360, color=border_color, linewidth=1.5)
    ax.add_patch(bottom_arc)
    
    # Decorative database rings
    mid_arc1 = patches.Arc((x + w/2, y + 3.5*h/6), w, h/3, theta1=180, theta2=360, color=border_color, linewidth=0.8, linestyle='--')
    ax.add_patch(mid_arc1)
    
    # Text
    ax.text(x + w/2, y + h/2 - 0.05, text, ha='center', va='center', fontsize=9.5, color="#212121", fontweight='bold', multialignment='center')

def draw_diamond(ax, x, y, w, h, text, bg_color="#fffde7", border_color="#fbc02d"):
    cx, cy = x + w/2, y + h/2
    pts = np.array([
        [cx, y],       # Top
        [x + w, cy],   # Right
        [cx, y + h],   # Bottom
        [x, cy]        # Left
    ])
    # Shadow layer
    shadow = patches.Polygon(pts + [0.03, -0.03], facecolor='none', edgecolor='none', path_effects=[shadow_effect])
    ax.add_patch(shadow)
    
    # Diamond layer
    diamond = patches.Polygon(pts, facecolor=bg_color, edgecolor=border_color, linewidth=1.5)
    ax.add_patch(diamond)
    
    # Text
    ax.text(cx, cy, text, ha='center', va='center', fontsize=8.5, color="#212121", fontweight='bold', multialignment='center')

def draw_arrow(ax, x1, y1, x2, y2, text="", linestyle='-', label_pos=0.5):
    # Professional filled arrowhead
    arrow = patches.FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>",
        mutation_scale=12,
        color="#37474f",
        linewidth=1.5,
        linestyle=linestyle
    )
    ax.add_patch(arrow)
    if text:
        cx = x1 + (x2 - x1) * label_pos
        cy = y1 + (y2 - y1) * label_pos
        ax.text(cx, cy + 0.1, text, ha='center', va='bottom', fontsize=8.5, color="#37474f", fontweight='bold')

def draw_angled_arrow(ax, points, text="", linestyle='-'):
    for i in range(len(points) - 2):
        ax.plot([points[i][0], points[i+1][0]], [points[i][1], points[i+1][1]], color="#37474f", linewidth=1.5, linestyle=linestyle)
    arrow = patches.FancyArrowPatch(
        points[-2], points[-1],
        arrowstyle="-|>",
        mutation_scale=12,
        color="#37474f",
        linewidth=1.5,
        linestyle=linestyle
    )
    ax.add_patch(arrow)
    if text:
        for i in range(len(points) - 1):
            if abs(points[i][1] - points[i+1][1]) < 0.01:
                cx = (points[i][0] + points[i+1][0]) / 2
                cy = points[i][1]
                ax.text(cx, cy + 0.1, text, ha='center', va='bottom', fontsize=8.5, color="#37474f", fontweight='bold')
                break

def setup_ax(fig_w, fig_h, xlim=(0, 10), ylim=(0, 5)):
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.axis('off')
    # Use clean white/light grey background frame
    fig.patch.set_facecolor('#fafafa')
    return fig, ax

# --- 1. Database Preparation Workflow ---
fig, ax = setup_ax(7.5, 3.4, (0, 10), (0, 4))
ax.text(5, 3.7, "Database Preparation Ingestion Pipeline (db_prepare_workflow)", ha='center', va='center', fontsize=12, fontweight='bold', color="#1a237e")

# Nodes
draw_rect(ax, 0.5, 2.7, 2.3, 0.6, "QS World Rankings File\n(Excel / CSV)", bg_color="#e8f0fe", border_color="#1a73e8")
draw_rect(ax, 0.5, 1.7, 2.3, 0.6, "SJR Scopus Quartiles File\n(Excel / CSV)", bg_color="#e8f0fe", border_color="#1a73e8")
draw_rect(ax, 0.5, 0.7, 2.3, 0.6, "KKU Author Affiliations\n(Excel / CSV)", bg_color="#e8f0fe", border_color="#1a73e8")

draw_rect(ax, 4.2, 1.6, 2.3, 0.8, "Data Ingestion Node\n(Normalization & Parsing)", bg_color="#e0f2f1", border_color="#00796b")
draw_cylinder(ax, 7.6, 1.5, 2.0, 1.0, "Seeded Local\nDatabase\n(SQLite / SQL)", bg_color="#fff8e1", border_color="#f57c00")

# Arrows
draw_arrow(ax, 2.8, 3.0, 4.2, 2.2)
draw_arrow(ax, 2.8, 2.0, 4.2, 2.0)
draw_arrow(ax, 2.8, 1.0, 4.2, 1.8)
draw_arrow(ax, 6.5, 2.0, 7.6, 2.0)

plt.tight_layout()
plt.savefig('fig_workflow_db_prep.png', bbox_inches='tight', facecolor=fig.get_facecolor())
plt.close()

# --- 2. Model 1: agent_gemini (Standalone Baseline) ---
fig, ax = setup_ax(7.5, 2.4, (0, 10), (0, 3))
ax.text(5, 2.6, "Model 1: agent_gemini (Standalone Baseline)", ha='center', va='center', fontsize=12, fontweight='bold', color="#1a237e")

draw_rect(ax, 0.5, 0.8, 1.8, 0.8, "Input Source\n(PDF / DOI Link)", bg_color="#e8f0fe", border_color="#1a73e8")
draw_rect(ax, 2.8, 0.8, 2.0, 0.8, "Text Extraction\n(PDF-to-Text / Crossref)", bg_color="#e0f2f1", border_color="#00796b")
draw_rect(ax, 5.3, 0.8, 1.8, 0.8, "Prompt Builder\n(Zero-Shot Context)", bg_color="#e0f2f1", border_color="#00796b")
draw_rect(ax, 7.6, 0.8, 1.9, 0.8, "Gemini 2.5-Pro LLM\n--> JSON Output", bg_color="#e8f5e9", border_color="#388e3c")

draw_arrow(ax, 2.3, 1.2, 2.8, 1.2)
draw_arrow(ax, 4.8, 1.2, 5.3, 1.2)
draw_arrow(ax, 7.1, 1.2, 7.6, 1.2)

plt.tight_layout()
plt.savefig('fig_workflow_gemini.png', bbox_inches='tight', facecolor=fig.get_facecolor())
plt.close()

# --- 3. Model 2: agent_gemini_DB (Database-Augmented) ---
fig, ax = setup_ax(8.5, 3.4, (0, 11), (0, 4))
ax.text(5.5, 3.6, "Model 2: agent_gemini_DB (Database-Augmented Metadata Agent)", ha='center', va='center', fontsize=12, fontweight='bold', color="#1a237e")

draw_rect(ax, 0.5, 1.6, 1.8, 0.8, "Input Source\n(PDF / DOI)", bg_color="#e8f0fe", border_color="#1a73e8")
draw_rect(ax, 2.8, 1.6, 2.0, 0.8, "Text Extraction\n(Identifiers & Text)", bg_color="#e0f2f1", border_color="#00796b")
draw_rect(ax, 5.3, 1.6, 2.0, 0.8, "Database Resolver\n(Query by ISSN/DOI/Name)", bg_color="#f3e5f5", border_color="#7b1fa2")
draw_cylinder(ax, 5.3, 0.2, 2.0, 0.9, "Local SQL Database\n(Rankings & Directory)", bg_color="#fff8e1", border_color="#f57c00")
draw_rect(ax, 7.8, 1.6, 2.0, 0.8, "Context Integrator\n--> Gemini 2.5-Pro\n--> JSON Output", bg_color="#e8f5e9", border_color="#388e3c")

draw_arrow(ax, 2.3, 2.0, 2.8, 2.0)
draw_arrow(ax, 4.8, 2.0, 5.3, 2.0)
draw_arrow(ax, 7.3, 2.0, 7.8, 2.0)

# DB lookup arrows
draw_arrow(ax, 6.3, 1.6, 6.3, 1.1, text="Query", linestyle='--')
draw_arrow(ax, 6.3, 1.1, 6.3, 1.6, text="Context", linestyle='--')

# Connect PDF text directly to integrator as well
draw_angled_arrow(ax, [(3.8, 2.4), (3.8, 3.1), (8.8, 3.1), (8.8, 2.45)])

plt.tight_layout()
plt.savefig('fig_workflow_gemini_db.png', bbox_inches='tight', facecolor=fig.get_facecolor())
plt.close()

# --- 4. Model 3: agent_gemini_DB-search (Search-Augmented) ---
fig, ax = setup_ax(10.2, 4.8, (0, 13), (0, 5))
ax.text(6.5, 4.6, "Model 3: agent_gemini_DB-search (Search-Augmented Metadata Agent)", ha='center', va='center', fontsize=12, fontweight='bold', color="#1a237e")

# Drawing nodes
draw_rect(ax, 0.5, 2.1, 1.6, 0.8, "Input Source\n(PDF / DOI)", bg_color="#e8f0fe", border_color="#1a73e8")
draw_rect(ax, 2.5, 2.1, 1.8, 0.8, "Text Extraction\n(Identifiers & Text)", bg_color="#e0f2f1", border_color="#00796b")
draw_rect(ax, 4.7, 2.1, 1.8, 0.8, "Local DB Query\n(SQLite lookups)", bg_color="#f3e5f5", border_color="#7b1fa2")
draw_cylinder(ax, 4.7, 0.4, 1.8, 0.9, "Local Database", bg_color="#fff8e1", border_color="#f57c00")
draw_diamond(ax, 6.9, 1.9, 1.8, 1.2, "Record Found\nin DB?", bg_color="#fffde7", border_color="#fbc02d")
draw_rect(ax, 9.1, 3.2, 1.8, 0.8, "Web Search Node\n(Google/Bing API)", bg_color="#ffebee", border_color="#d32f2f")
draw_rect(ax, 9.1, 1.0, 1.8, 0.8, "Context Integrator", bg_color="#e0f7fa", border_color="#0097a7")
draw_rect(ax, 11.3, 2.1, 1.5, 0.8, "Gemini 2.5-Pro\n--> JSON", bg_color="#e8f5e9", border_color="#388e3c")

# Flow arrows
draw_arrow(ax, 2.1, 2.5, 2.5, 2.5)
draw_arrow(ax, 4.3, 2.5, 4.7, 2.5)
draw_arrow(ax, 6.5, 2.5, 6.9, 2.5)

draw_arrow(ax, 5.6, 2.1, 5.6, 1.3, linestyle='--')
draw_arrow(ax, 5.6, 1.3, 5.6, 2.1, linestyle='--')

draw_arrow(ax, 8.7, 2.5, 9.1, 3.6, text="No")
draw_arrow(ax, 7.8, 1.9, 9.1, 1.4, text="Yes")
draw_arrow(ax, 10.0, 3.2, 10.0, 1.8)

# Input text feed directly to integrator
draw_angled_arrow(ax, [(3.4, 2.1), (3.4, 0.1), (10.0, 0.1), (10.0, 0.98)])


# Final LLM call
draw_arrow(ax, 10.9, 1.4, 11.3, 2.5)

plt.tight_layout()
plt.savefig('fig_workflow_gemini_db_search.png', bbox_inches='tight', facecolor=fig.get_facecolor())
plt.close()

# --- 5. Model 4: agent_gemini_DB-search_optimized (Optimized Hybrid Workflow) ---
fig, ax = setup_ax(11.5, 5.0, (0, 14), (0, 5))
ax.text(7.0, 4.6, "Recommended Optimized Hybrid Workflow (agent_gemini_DB-search_optimized)", ha='center', va='center', fontsize=12, fontweight='bold', color="#00796b")

# Drawing nodes
draw_rect(ax, 0.5, 2.2, 1.5, 0.8, "Input Source\n(PDF / DOI)", bg_color="#e8f0fe", border_color="#1a73e8")
draw_rect(ax, 2.4, 2.2, 1.7, 0.8, "Core Text Extractor\n(LLM: Title, ISSN, DOI)", bg_color="#e0f2f1", border_color="#00796b")
draw_rect(ax, 4.5, 2.2, 1.7, 0.8, "Local DB Query\n(Query by ISSN/DOI)", bg_color="#f3e5f5", border_color="#7b1fa2")
draw_cylinder(ax, 4.5, 0.3, 1.7, 0.9, "Local Database\n(Rankings & Directory)", bg_color="#fff8e1", border_color="#f57c00")
draw_diamond(ax, 6.6, 2.0, 1.8, 1.2, "Record Found\nin DB?", bg_color="#fffde7", border_color="#fbc02d")

draw_rect(ax, 6.6, 0.4, 1.8, 0.8, "Restricted Search\n(Web Search: Text Only)", bg_color="#ffebee", border_color="#d32f2f")
draw_rect(ax, 8.8, 0.4, 1.8, 0.8, "Deterministic Matcher\n(Backend Joins)", bg_color="#e0f2f1", border_color="#00796b")

draw_rect(ax, 11.0, 1.2, 1.6, 0.8, "Context Integrator", bg_color="#e0f7fa", border_color="#0097a7")
draw_rect(ax, 11.0, 2.4, 1.6, 0.8, "LLM Synthesis\n--> JSON Output", bg_color="#e8f5e9", border_color="#388e3c")

# Flow arrows
draw_arrow(ax, 2.0, 2.6, 2.4, 2.6)
draw_arrow(ax, 4.1, 2.6, 4.5, 2.6)
draw_arrow(ax, 6.2, 2.6, 6.6, 2.6)

# DB query bidirectional
draw_arrow(ax, 5.35, 2.2, 5.35, 1.2, linestyle='--')
draw_arrow(ax, 5.35, 1.2, 5.35, 2.2, linestyle='--')

# Decision branches
# Yes branch goes up, right, down
draw_angled_arrow(ax, [(7.5, 3.2), (7.5, 3.5), (11.8, 3.5), (11.8, 2.02)], text="Yes")
# No branch goes down
draw_arrow(ax, 7.5, 2.0, 7.5, 1.2, text="No")

# Search to Deterministic Matcher
draw_arrow(ax, 8.4, 0.8, 8.8, 0.8)

# DB link to Deterministic Matcher (dashed)
draw_arrow(ax, 6.2, 0.6, 8.8, 0.6, linestyle='--')

# Matcher to Integrator
draw_arrow(ax, 10.6, 0.8, 11.0, 1.6)

# Integrator to LLM Synthesis
draw_arrow(ax, 11.8, 2.0, 11.8, 2.38)

plt.tight_layout()
plt.savefig('fig_workflow_optimized.png', bbox_inches='tight', facecolor=fig.get_facecolor())
plt.close()

print("Premium flowchart diagrams generated successfully.")
