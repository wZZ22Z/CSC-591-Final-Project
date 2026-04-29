from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt


SLIDE_DIR = Path(__file__).resolve().parent
OUT = SLIDE_DIR / "CSC591_Final_Project_KV_Cache_Quantization.pptx"

INK = RGBColor(23, 32, 51)
MUTED = RGBColor(92, 102, 122)
ACCENT = RGBColor(31, 119, 180)
ORANGE = RGBColor(242, 142, 43)
LINE = RGBColor(216, 222, 234)
LIGHT = RGBColor(242, 245, 249)
WHITE = RGBColor(255, 255, 255)


def add_bg(slide):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = WHITE


def textbox(slide, x, y, w, h, text="", font_size=18, color=INK, bold=False, align=None):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    tf.word_wrap = True
    p = tf.paragraphs[0]
    if align is not None:
        p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.color.rgb = color
    return box


def title(slide, text, subtitle=None):
    textbox(slide, 0.65, 0.35, 12.0, 0.45, text, font_size=26, bold=True)
    if subtitle:
        textbox(slide, 0.67, 0.82, 11.6, 0.32, subtitle, font_size=13, color=MUTED)
    line = slide.shapes.add_shape(1, Inches(0.65), Inches(1.16), Inches(12.0), Inches(0.01))
    line.fill.solid()
    line.fill.fore_color.rgb = LINE
    line.line.color.rgb = LINE


def footer(slide, left, num):
    textbox(slide, 0.65, 7.13, 8.0, 0.25, left, font_size=10, color=MUTED)
    textbox(slide, 11.7, 7.13, 0.95, 0.25, f"{num} / 14", font_size=10, color=MUTED, align=PP_ALIGN.RIGHT)


def bullet_list(slide, x, y, w, h, items, font_size=15, color=INK):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = item
        p.level = 0
        p.font.size = Pt(font_size)
        p.font.color.rgb = color
        p.space_after = Pt(7)
    return box


def callout(slide, x, y, w, h, text, color=ACCENT):
    shape = slide.shapes.add_shape(1, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = RGBColor(238, 246, 253)
    shape.line.color.rgb = RGBColor(172, 210, 238)
    bar = slide.shapes.add_shape(1, Inches(x), Inches(y), Inches(0.06), Inches(h))
    bar.fill.solid()
    bar.fill.fore_color.rgb = color
    bar.line.color.rgb = color
    textbox(slide, x + 0.18, y + 0.11, w - 0.3, h - 0.16, text, font_size=16)


def add_picture_fit(slide, path, x, y, max_w, max_h):
    from PIL import Image

    img = Image.open(path)
    iw, ih = img.size
    scale = min(max_w / iw, max_h / ih)
    w = iw * scale
    h = ih * scale
    left = x + (max_w - w) / 2
    top = y + (max_h - h) / 2
    slide.shapes.add_picture(str(path), Inches(left), Inches(top), width=Inches(w), height=Inches(h))


def add_table(slide, x, y, w, h, rows, col_widths=None, font_size=10):
    table_shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(h))
    table = table_shape.table
    if col_widths:
        for i, width in enumerate(col_widths):
            table.columns[i].width = Inches(width)
    for r_idx, row in enumerate(rows):
        for c_idx, value in enumerate(row):
            cell = table.cell(r_idx, c_idx)
            cell.text = str(value)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.04)
            cell.margin_right = Inches(0.04)
            cell.margin_top = Inches(0.02)
            cell.margin_bottom = Inches(0.02)
            fill = cell.fill
            fill.solid()
            fill.fore_color.rgb = LIGHT if r_idx == 0 else WHITE
            for p in cell.text_frame.paragraphs:
                p.font.size = Pt(font_size)
                p.font.color.rgb = INK
                if r_idx == 0:
                    p.font.bold = True
                if c_idx >= 2:
                    p.alignment = PP_ALIGN.RIGHT
    return table_shape


def metric(slide, x, y, w, h, number, label):
    shape = slide.shapes.add_shape(1, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = LIGHT
    shape.line.color.rgb = LINE
    textbox(slide, x + 0.15, y + 0.15, w - 0.3, 0.36, number, font_size=18, color=ACCENT, bold=True)
    textbox(slide, x + 0.15, y + 0.55, w - 0.3, 0.38, label, font_size=12, color=INK)


def make_deck():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # 1
    slide = prs.slides.add_slide(blank)
    add_bg(slide)
    textbox(slide, 0.8, 0.75, 11.8, 0.55, "CSC591-Final Project", 28, bold=True)
    textbox(slide, 0.82, 1.42, 11.8, 0.48, "KV Cache Quantization", 22, bold=True, color=ACCENT)
    textbox(slide, 0.84, 1.98, 11.8, 0.36, "Group member: Zizhong Wang", 15, color=MUTED)
    textbox(slide, 0.84, 2.48, 10.8, 0.45, "Asymmetric K/V bit allocation and fine-grained KV cache quantization for long-context QA.", 14, color=MUTED)
    metric(slide, 0.85, 3.25, 3.4, 1.05, "4096", "Context length")
    metric(slide, 4.7, 3.25, 3.4, 1.05, "25", "RULER Hotpot samples")
    metric(slide, 8.55, 3.25, 3.4, 1.05, "0.125x-0.25x", "KIVI KV payload")
    callout(slide, 0.85, 4.75, 11.1, 0.75, "Proposal question: under a limited bit budget, should extra precision go to K or V? KIVI is the baseline; layer/head-aware allocation is the extension.")
    footer(slide, "CSC591-Final Project", 1)

    # 2
    slide = prs.slides.add_slide(blank)
    add_bg(slide)
    title(slide, "Background and Motivation")
    bullet_list(slide, 1.0, 1.55, 11.2, 2.8, [
        "Long-context decoding stores a KV cache for every layer, head, and token.",
        "KV memory grows linearly with context length and can become a bottleneck at 4K+ context.",
        "Quantizing KV cache can reduce memory, but overly coarse quantization can damage retrieval QA accuracy.",
        "Goal: preserve long-context accuracy while reducing KV payload and memory footprint.",
    ], font_size=16)
    callout(slide, 1.0, 4.95, 10.9, 0.72, "The core evaluation uses RULER Hotpot at context length 4096 to stress long-context retrieval.")
    footer(slide, "Motivation", 2)

    # 3
    slide = prs.slides.add_slide(blank)
    add_bg(slide)
    title(slide, "SOTA Method: KIVI")
    bullet_list(slide, 0.95, 1.45, 5.7, 3.35, [
        "KIVI quantizes older KV cache while keeping a residual window of recent tokens in FP16.",
        "It uses asymmetric treatment of K and V: K per-channel, V per-token.",
        "This is motivated by different outlier structure in keys and values.",
        "In this project, KIVI-style quantization is the baseline foundation for controlled bit-allocation tests.",
    ], font_size=15.5)
    add_table(slide, 7.0, 1.55, 5.2, 2.5, [
        ["Component", "KIVI-style setting"],
        ["Recent KV", "FP16 residual window"],
        ["Older K", "per-channel quantization"],
        ["Older V", "per-token quantization"],
        ["Grouping", "token groups"],
    ], col_widths=[1.7, 3.5], font_size=11)
    callout(slide, 7.0, 4.45, 5.2, 0.9, "Our experiments first reproduce this direction, then test whether layer/head-aware allocation improves efficiency.")
    footer(slide, "SOTA", 3)

    # 4
    slide = prs.slides.add_slide(blank)
    add_bg(slide)
    title(slide, "Observed K Outliers Across Models")
    add_picture_fit(slide, SLIDE_DIR / "figures/qwen3_8b_k_outlier_abs3d.png", 0.55, 1.35, 5.9, 4.9)
    add_picture_fit(slide, SLIDE_DIR / "figures/llama3_1_8b_k_outlier_abs3d.png", 6.9, 1.35, 5.9, 4.9)
    textbox(slide, 0.75, 6.15, 5.55, 0.34, "Qwen3-8B: prompt00, layer00, head03", 10, color=MUTED, align=PP_ALIGN.CENTER)
    textbox(slide, 7.1, 6.15, 5.55, 0.34, "Llama-3.1-8B: prompt00, layer08, head03", 10, color=MUTED, align=PP_ALIGN.CENTER)
    callout(slide, 1.0, 6.52, 11.2, 0.45, "Both models show sparse high-magnitude key activations, supporting KIVI's K per-channel quantization motivation.")
    footer(slide, "K outlier evidence", 4)

    # 5
    slide = prs.slides.add_slide(blank)
    add_bg(slide)
    title(slide, "Our Contributions")
    bullet_list(slide, 0.95, 1.45, 11.4, 3.7, [
        "Directly test the proposal question: K4/V2 vs K2/V4 under similar payload.",
        "Reproduce KIVI-style residual-window KV quantization on Qwen3-8B and Llama-3.1-8B.",
        "Compare all-token quantization against KIVI-style residual-window quantization.",
        "Implement config-driven layer/head KV quantization with JSON overrides.",
        "Evaluate layerwise/headwise high-bit allocation and granularity as advanced extensions.",
    ], font_size=15.5)
    callout(slide, 0.95, 5.65, 11.3, 0.72, "Main finding: Qwen3-8B shows a better observed trade-off when extra bits go to K rather than V under matched payload.")
    footer(slide, "Contributions", 5)

    # 6
    slide = prs.slides.add_slide(blank)
    add_bg(slide)
    title(slide, "Design and Implementation")
    bullet_list(slide, 0.85, 1.35, 5.75, 4.2, [
        "QuantizedCacheStepper applies quantization during cached decoding.",
        "AsymmetricKVQuantizer supports global, layerwise, headwise, and layer-head configs.",
        "Layer/head JSON overrides resolve to per-layer/per-head K/V bit and granularity settings.",
        "Evaluation scripts collect quality, memory estimates, context scaling, and lm_eval accuracy.",
    ], font_size=14.2)
    add_table(slide, 7.05, 1.45, 5.35, 3.1, [
        ["Module", "Role"],
        ["src/quant/kv_quantizer.py", "KV quantization logic"],
        ["src/eval/eval_quality.py", "next-token quality"],
        ["src/eval/eval_memory.py", "KV memory estimate"],
        ["src/eval/eval_lm_eval.py", "RULER accuracy"],
        ["run_*_acc_25.sh", "one-step final runs"],
    ], col_widths=[2.35, 3.0], font_size=10)
    footer(slide, "Design", 6)

    # 7
    slide = prs.slides.add_slide(blank)
    add_bg(slide)
    title(slide, "Experimental Setup")
    add_table(slide, 0.75, 1.35, 11.85, 3.25, [
        ["Item", "Setting"],
        ["Task", "ruler_qa_hotpot"],
        ["Accuracy eval", "lm_eval, limit=25, num_fewshot=0"],
        ["Context length", "4096"],
        ["Batch size", "1"],
        ["Residual window", "128 recent KV tokens in FP16"],
        ["Group size", "32"],
        ["Quant mode", "asymmetric_minmax"],
    ], col_widths=[2.6, 9.25], font_size=11)
    add_table(slide, 0.75, 4.95, 11.85, 1.25, [
        ["Run", "Model(s)", "Purpose"],
        ["KIVI-style sweep", "Qwen3-8B, Llama-3.1-8B", "KIVI reproduction"],
        ["K/V bit allocation", "Qwen3-8B, Llama-3.1-8B", "K4/V2 vs K2/V4 under matched payload"],
        ["Layerwise granularity", "Qwen3-8B", "fixed layers, only granularity changes"],
    ], col_widths=[2.7, 3.0, 6.15], font_size=9.5)
    textbox(slide, 0.82, 6.35, 11.65, 0.32, "Note: lm_eval payload ratio is average K/V payload bits vs FP16 and excludes scale/residual overhead; memory_table ratios include residual-window and scale-overhead estimates.", 9.5, color=MUTED)
    footer(slide, "Experimental setup", 7)

    # 8
    slide = prs.slides.add_slide(blank)
    add_bg(slide)
    title(slide, "KIVI Reproduction: Accuracy vs Payload")
    add_table(slide, 0.75, 1.35, 11.85, 4.05, [
        ["Model", "Config", "Payload vs FP16", "Accuracy"],
        ["Qwen3-8B", "FP16 baseline", "1.0000", "0.56"],
        ["Qwen3-8B", "KIVI K2/V2", "0.1250", "0.64"],
        ["Qwen3-8B", "KIVI K4/V2", "0.1875", "0.60"],
        ["Qwen3-8B", "KIVI K2/V4", "0.1875", "0.48"],
        ["Qwen3-8B", "KIVI K4/V4", "0.2500", "0.56"],
        ["Llama-3.1-8B", "FP16 baseline", "1.0000", "0.64"],
        ["Llama-3.1-8B", "KIVI K2/V2", "0.1250", "0.64"],
        ["Llama-3.1-8B", "KIVI K4/V4", "0.2500", "0.64"],
    ], col_widths=[2.25, 5.15, 2.25, 1.4], font_size=11)
    callout(slide, 0.75, 5.7, 11.85, 0.72, "KIVI-style residual-window quantization preserves baseline-level accuracy on this 25-sample subset. It is the baseline task before the proposal's K/V allocation comparison.")
    footer(slide, "Claim 1", 8)

    # 9
    slide = prs.slides.add_slide(blank)
    add_bg(slide)
    title(slide, "Core Proposal Question: More Bits to K or V?")
    add_table(slide, 0.7, 1.35, 11.95, 3.15, [
        ["Model / setting", "K4/V2 accuracy", "K2/V4 accuracy", "Payload", "Observed direction"],
        ["Qwen3-8B, KIVI-style", "0.60", "0.48", "0.1875", "K > V"],
        ["Qwen3-8B, all-token Kpc/Vpt", "0.32", "0.12", "0.1875", "K > V"],
        ["Qwen3-8B, all-token Kpt/Vpt", "0.32", "0.08", "0.1875", "K > V"],
        ["Llama-3.1-8B, KIVI-style", "0.64", "0.64", "0.1875", "Tie on 25 samples"],
    ], col_widths=[3.45, 2.0, 2.0, 1.35, 2.4], font_size=10.2)
    callout(slide, 0.85, 4.95, 11.55, 0.88, "Interpretation: under matched payload, Qwen3-8B consistently benefits more from extra K bits than extra V bits. Llama-3.1-8B is insensitive on this small 25-sample subset.")
    textbox(slide, 0.85, 6.12, 11.45, 0.32, "Because one sample changes accuracy by 0.04, this is reported as an observed trade-off rather than a definitive statistical claim.", 10.2, color=MUTED)
    footer(slide, "Proposal question", 9)

    # 10
    slide = prs.slides.add_slide(blank)
    add_bg(slide)
    title(slide, "Fine-Grained Layerwise Setup")
    textbox(slide, 0.9, 1.45, 5.6, 0.35, "Fixed across runs", 14, bold=True, color=MUTED)
    bullet_list(slide, 0.95, 1.9, 5.8, 2.5, [
        "Default low-bit setting: K2/V2",
        "Selected high-bit layers: 0,1,2,3 use K4/V4",
        "Residual window: 128",
        "Group size: 32",
        "Payload-bit ratio: 0.1389",
    ], font_size=14)
    textbox(slide, 7.0, 1.45, 5.3, 0.35, "Only variable changed", 14, bold=True, color=MUTED)
    textbox(slide, 7.0, 1.95, 5.1, 0.75, "Kpc/Vpt   Kpc/Vpc\nKpt/Vpc   Kpt/Vpt", 18, color=ACCENT, bold=True)
    textbox(slide, 7.0, 2.85, 5.2, 0.7, "pc = per-channel, pt = per-token\nExample: Kpc/Vpt = K per-channel, V per-token", 12, color=INK)
    callout(slide, 7.0, 4.0, 5.0, 0.95, "This isolates granularity from bits, layers, residual window, and payload.")
    footer(slide, "Fine-grained setup", 10)

    # 11
    slide = prs.slides.add_slide(blank)
    add_bg(slide)
    title(slide, "Layerwise Granularity Result")
    add_picture_fit(slide, SLIDE_DIR / "figures/fig2_layerwise_granularity_accuracy.png", 1.35, 1.35, 10.65, 4.85)
    textbox(slide, 1.3, 6.28, 10.7, 0.32, "With the same layers, bits, and payload, K per-channel preserves baseline-level accuracy on this 25-sample subset.", 11, color=MUTED, align=PP_ALIGN.CENTER)
    footer(slide, "Advanced extension", 11)

    # 12
    slide = prs.slides.add_slide(blank)
    add_bg(slide)
    title(slide, "Observed Efficiency Frontier")
    add_picture_fit(slide, SLIDE_DIR / "figures/fig3_efficiency_frontier.png", 1.35, 1.35, 10.65, 4.85)
    textbox(slide, 1.3, 6.28, 10.7, 0.32, "Selective layerwise allocation shows a better observed accuracy/payload trade-off than global high-bit allocation.", 11, color=MUTED, align=PP_ALIGN.CENTER)
    footer(slide, "Advanced extension", 12)

    # 13
    slide = prs.slides.add_slide(blank)
    add_bg(slide)
    title(slide, "Preliminary Headwise Evidence")
    add_picture_fit(slide, SLIDE_DIR / "figures/fig4_headwise_quality_memory.png", 0.65, 1.35, 6.0, 4.5)
    add_table(slide, 7.0, 1.45, 5.55, 2.0, [
        ["Config", "Memory ratio", "Avg NLL"],
        ["Headwise K4/V2 Kpc/Vpt", "0.1714", "9.65e-06"],
        ["Headwise K2/V4 Kpc/Vpt", "0.1714", "3.28e-05"],
        ["Headwise K4/V2 Kpt/Vpt", "0.1750", "7.73"],
    ], col_widths=[3.05, 1.25, 1.25], font_size=10)
    textbox(slide, 7.05, 3.95, 5.35, 0.9, "This is a quality/NLL proxy, not lm_eval accuracy. Treat it as preliminary appendix evidence.", 12, color=MUTED)
    footer(slide, "Appendix", 13)

    # 14
    slide = prs.slides.add_slide(blank)
    add_bg(slide)
    title(slide, "Conclusion and Reproducibility")
    bullet_list(slide, 0.85, 1.35, 6.15, 3.6, [
        "KIVI-style residual-window KV quantization is reproduced on Qwen3-8B and Llama-3.1-8B.",
        "Under matched payload, observed Qwen3-8B results favor K4/V2 over K2/V4.",
        "Residual-window mechanics matter: all-token K2/V2 collapses, while KIVI K2/V2 preserves baseline-level accuracy.",
        "Layerwise allocation and granularity are advanced extensions beyond the proposal baseline.",
        "Headwise results are preliminary NLL/memory evidence, not final accuracy evidence.",
    ], font_size=13.5)
    cmd_bg = slide.shapes.add_shape(1, Inches(7.25), Inches(1.35), Inches(5.25), Inches(1.8))
    cmd_bg.fill.solid()
    cmd_bg.fill.fore_color.rgb = RGBColor(17, 24, 39)
    cmd_bg.line.color.rgb = RGBColor(17, 24, 39)
    textbox(slide, 7.42, 1.5, 4.92, 1.45,
            "bash run_kivi_eval.sh --model all\n"
            "bash run_layerwise_granularity_acc_25.sh\n"
            "bash run_headwise_acc_25.sh",
            font_size=11, color=WHITE)
    bullet_list(slide, 7.35, 3.55, 5.1, 1.8, [
        "Figures: slide/figures/*.png",
        "Tables: slide/tables/*.csv",
        "Configs/scripts: slide/configs/",
        "Full writeup: slide/result_source.md",
    ], font_size=12)
    footer(slide, "Conclusion", 14)

    prs.save(OUT)


if __name__ == "__main__":
    make_deck()
    print(OUT)
