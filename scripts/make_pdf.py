"""Build the one-file explainer PDF: black ink on white, block diagram, accuracy and cost.

    python scripts/make_pdf.py        # -> out/callai_architecture.pdf
"""
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parent.parent
W, H = A4
M = 46.0
NL = chr(10)
c = canvas.Canvas(str(ROOT / "out/callai_architecture.pdf"), pagesize=A4)
c.setStrokeColorRGB(0, 0, 0)
c.setFillColorRGB(0, 0, 0)


def text(x, y, s, size=9.5, font="Helvetica", lead=13):
    c.setFont(font, size)
    for line in s.split(NL):
        c.drawString(x, y, line)
        y -= lead
    return y


def wrap(s, size=9.5, font="Helvetica", width=W - 2 * M):
    lines, cur = [], ""
    for w in s.split():
        t = (cur + " " + w).strip()
        if c.stringWidth(t, font, size) > width:
            lines.append(cur)
            cur = w
        else:
            cur = t
    lines.append(cur)
    return NL.join(lines)


def para(x, y, s, size=9.5, font="Helvetica", lead=13, width=W - 2 * M):
    return text(x, y, wrap(s, size, font, width), size, font, lead)


def heading(y, s, size=12):
    y -= 8
    c.setFont("Helvetica-Bold", size)
    c.drawString(M, y, s)
    c.setLineWidth(0.6)
    c.line(M, y - 5, W - M, y - 5)
    return y - 20


def box(x, y, w, h, title, body, tsize=9.5, bsize=8.3):
    """h is a minimum; the box grows to fit however many lines the body wraps to."""
    lines = wrap(body, bsize, "Helvetica", w - 18).split(NL)
    h = max(h, 26 + len(lines) * 10.5 + 6)
    c.setLineWidth(0.9)
    c.roundRect(x, y - h, w, h, 5)
    c.setFont("Helvetica-Bold", tsize)
    c.drawString(x + 9, y - 15, title)
    yy = y - 28
    c.setFont("Helvetica", bsize)
    for line in lines:
        c.drawString(x + 9, yy, line)
        yy -= 10.5
    return y - h


def arrow(x, y0, y1):
    c.setLineWidth(0.9)
    c.line(x, y0, x, y1 + 5)
    c.line(x - 3.5, y1 + 6, x, y1)
    c.line(x + 3.5, y1 + 6, x, y1)


def table(y, rows, cols, bold_rows=(), size=8.6, lead=14.5, pad=5):
    c.setLineWidth(0.5)
    for i, row in enumerate(rows):
        c.setFont("Helvetica-Bold" if i == 0 or i in bold_rows else "Helvetica", size)
        x = M
        for cell, cw in zip(row, cols):
            c.drawString(x + pad, y - 10, str(cell))
            x += cw
        if i == 0:
            c.line(M, y - 14, M + sum(cols), y - 14)
        y -= lead
    c.line(M, y + lead - 14, M + sum(cols), y + lead - 14)
    return y - 6


# ---------------------------------------------------------------- page 1
c.setFont("Helvetica-Bold", 17)
c.drawString(M, H - M - 4, "Call classification for the OTR helpline")
c.setFont("Helvetica", 10)
c.drawString(M, H - M - 22, "How the system works, what it costs, and how accurate it is compared with Gemini.")
y = H - M - 40

y = heading(y, "How it works")
bw = W - 2 * M - 110
bx = M + 55
y -= 2
y = box(bx, y, bw, 32, "1.  The call recording", "A .wav file from the helpline, about two minutes long on average.")
arrow(bx + bw / 2, y, y - 11)
y -= 11
y = box(bx, y, bw, 44, "2.  Speech to text",
        "Qwen3-ASR (1.7 billion parameters) writes down what was said, in Hindi, English or a mix of the two. It runs "
        "on our own GPU at about 6 times faster than real time. Nothing leaves the machine.")
arrow(bx + bw / 2, y, y - 11)
y -= 11
y = box(bx, y, bw, 44, "3.  Find similar calls we have already labelled by hand",
        "A search model (bge-m3) turns the transcript into a fingerprint and pulls out the 6 most similar calls from "
        "1,261 that a human has labelled. Those go into the next step as worked examples.")
arrow(bx + bw / 2, y, y - 11)
y -= 11
y = box(bx, y, bw, 44, "4.  Decide the label",
        "Qwen3-4B reads the transcript together with those 6 examples and the category list, and picks a category and "
        "a sub-category. There are two versions of this step: the stock model, which is the most accurate, and a "
        "version trained on our own 8,000 labelled calls, which is five times cheaper to run and slightly less "
        "accurate. Both are in the cost table overleaf.")
arrow(bx + bw / 2, y, y - 11)
y -= 11
y = box(bx, y, bw, 40, "5.  Ask the neighbours",
        "If the 3 most similar hand-labelled calls all agree with each other, their label wins over the model's. When "
        "they agree like that, they are right about 96% of the time.")
arrow(bx + bw / 2, y, y - 11)
y -= 11
y = box(bx, y, bw, 40, "6.  The result",
        "One of the 61 resolution groups, plus a confidence score and the sentence from the call that justifies it, so "
        "a person can check the decision in seconds.")
arrow(bx + bw / 2, y, y - 11)
y -= 11
y = box(bx, y, bw, 46, "7.  Answer it, or send it to a person",
        "A second, very cheap classifier runs on the CPU at the same time. On the 75% of calls where it and the main "
        "model agree, the answer is right 92% of the time and can go out automatically. Where they disagree, the call "
        "goes to a person. That disagreement is the review queue.")

c.setFont("Helvetica-Oblique", 8.2)
c.drawString(M, M + 10, "Page 1 of 2   -   every model above runs on our own hardware; no call audio or transcript is "
                        "sent to any outside service.")
c.showPage()

# ---------------------------------------------------------------- page 2
c.setStrokeColorRGB(0, 0, 0)
c.setFillColorRGB(0, 0, 0)
y = H - M
y = heading(y, "How accurate it is")
y = para(M, y, "Measured on the same 300 calls, never used for training or as examples. 'Category' is the 7-way "
               "top level, 'group' is the 61-way resolution group that decides the answer, 'exact' is the full "
               "197-way sub-category. Gemini's own labels for those same calls are the bar. Read the note at the "
               "foot of this page on what the reference labels are before quoting these figures.")
y -= 6
cols = [242, 80, 80, 80]
rows = [["system", "category", "group", "exact"],
        ["Gemini (what the portal uses today)", "0.821", "0.679", "0.366"],
        ["Ours: 4B + similar calls + neighbour check", "0.900", "0.797", "0.545"],
        ["Ours: 4B trained on our calls, single pass", "-", "0.741", "0.352"],
        ["Ours: CPU only, no GPU at all", "-", "0.769", "-"],
        ["The same 4B model untrained, no examples", "0.800", "0.597", "0.376"]]
y = table(y, rows, cols, bold_rows=(2,))
y = para(M, y - 2, "Read the first two rows. Our system gets the top-level category right 90% of the time against "
                   "Gemini's 82%, the resolution group right 80% against 68%, and the exact sub-category right half "
                   "again as often. For scale: a second, independent labeller agreed with the first 78% of the time, "
                   "so about 0.80 at group level is close to the ceiling this reference can measure.")
y -= 4
y = para(M, y, "The transcripts are better too. Judged by a third, independent speech model on the same audio, ours "
               "recover 89% of the words it heard against Gemini's 76%, and are closer on 26 of 27 calls.")

y -= 6
c.setFont("Helvetica-Bold", 9)
c.drawString(M, y, "About the reference labels")
y = para(M, y - 13, "The 300 reference labels were produced by AI labellers reading the portal's own transcripts, "
                    "then adjudicated - they are not human-verified against the audio. So \"beats Gemini\" means agrees "
                    "better with that reference. Our retrieval examples carry labels from the same source, which works "
                    "in our favour; Gemini never saw them. Having a Hindi speaker label 40-50 recordings from the audio "
                    "is the check that would settle it.", size=8.6, lead=11)
y = heading(y - 4, "What it costs")
y = para(M, y, "Per 1,000 calls, including turning the audio into text. The Gemini rows are list prices. Our rows are "
               "measured throughput on our own hardware, priced at AWS EC2 list rates: a g4dn.xlarge GPU instance at "
               "$0.53 an hour on demand and roughly $0.16 an hour on spot, and a c7i.2xlarge CPU instance at $0.36 an "
               "hour. Check the rates before quoting them, they move.")
y -= 6
cols2 = [222, 76, 76, 68, 60]
rows2 = [["option", "speech", "labelling", "total", "group acc."],
         ["Gemini 2.5 Flash", "$1.30", "$1.10", "$2.40", "0.679"],
         ["Gemini 2.5 Pro", "$8.70", "$6.40", "$15.00", "n/a"],
         ["Ours, EC2 on demand, best accuracy", "$2.66", "$5.10", "$7.76", "0.797"],
         ["Ours, EC2 on demand, trained model", "$2.66", "$0.92", "$3.58", "0.741"],
         ["Ours, EC2 on demand, CPU classifier", "$2.66", "$0.03", "$2.69", "0.769"],
         ["Ours, EC2 spot, trained model", "$0.81", "$0.28", "$1.09", "0.741"],
         ["Ours, EC2 spot, best accuracy", "$0.81", "$1.55", "$2.36", "0.797"],
         ["Ours, the laptop we already own", "$0.01", "$0.04", "$0.05", "0.797"]]
y = table(y, rows2, cols2, bold_rows=(6, 8))
y = para(M, y - 2, "The honest summary: on full-price EC2 GPU instances we are not cheaper than Gemini Flash. Flash is "
                   "genuinely cheap. We are cheaper on spot instances, and effectively free on hardware that is already "
                   "paid for. The helpline handles about 400 calls a day and one laptop handles about 1,000, so this "
                   "volume needs no cloud at all.")
y -= 4
y = para(M, y, "One caveat, and it is in our favour: the labelling speeds were measured on an Intel Arc integrated GPU, "
               "which is slower than the EC2 GPU those rows are priced against. The EC2 figures are therefore an upper "
               "bound on what it would really cost.")

y = heading(y - 4, "Why choose this over Gemini")
for b in ["It is more accurate at every level, including the transcript itself.",
          "It gives a confidence number, so the calls it is sure about can be answered automatically and the rest sent "
          "to a person. Gemini returns a label with no usable measure of how much to trust it.",
          "No per-call dependence on an outside service, and recordings never leave our machine.",
          "The taxonomy, the rules and the training data are ours, so it improves as more calls are labelled."]:
    c.setFont("Helvetica", 9.5)
    c.drawString(M + 4, y, "-")
    y = para(M + 14, y, b, width=W - 2 * M - 14) - 2

c.setFont("Helvetica-Oblique", 8.2)
c.setFont("Helvetica-Oblique", 8.2)
c.drawString(M, M + 10, "Page 2 of 2   -   300 held-out calls, excluded from all training and retrieval.")
c.showPage()
c.save()
print("wrote out/callai_architecture.pdf")
