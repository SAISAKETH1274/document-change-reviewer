"""Generate the public synthetic demo files."""

from pathlib import Path
from textwrap import wrap

from reportlab.lib.pagesizes import LETTER
from reportlab.pdfgen import canvas


BEFORE = [
    [
        ("1. Vendor onboarding", "Every vendor must have a named sponsor before access is approved."),
        ("2. Incident notification", "The vendor must notify the access team within 30 days of a suspected incident."),
        ("3. Access review", "The sponsor must review vendor accounts every quarter and record the decision."),
        ("4. Access approval", "The access team must approve privileged access before granting it."),
    ],
    [
        ("5. Temporary access", "Contractor access may remain active for up to 90 days after the engagement ends."),
        ("6. Record retention", "Approval records must be retained for two years."),
    ],
]
AFTER = [
    [
        ("1. Vendor onboarding", "Every vendor must have a named sponsor before access is approved."),
        ("2. Incident notification", "The vendor must notify the access team within 10 days of a suspected incident."),
        ("3. Access approval", "The access team must approve privileged access before granting it."),
        ("4. Record retention", "Approval records must be retained for two years."),
    ],
    [
        ("5. Access review", "The sponsor must review vendor accounts every quarter and record the decision."),
        ("6. Emergency access", "Emergency permissions must expire after 24 hours unless a sponsor renews them."),
    ],
]
ADVANCED_BEFORE = [
    *BEFORE,
    [
        ("7. Backup controls", "Operators must encrypt backup archives with approved keys. The recovery team must test restoration monthly and record the results."),
        ("8. Service handoff", "The outgoing vendor must transfer the operations manual and open tickets."),
        ("9. Contact update", "The sponsor must confirm the replacement vendor's escalation contacts."),
    ],
]
ADVANCED_AFTER = [
    *AFTER,
    [
        ("7. Backup encryption", "Operators must encrypt backup archives with approved keys."),
        ("8. Recovery testing", "The recovery team must test restoration monthly and record the results."),
        ("9. Vendor transition", "The outgoing vendor must transfer the operations manual and open tickets. The sponsor must confirm the replacement vendor's escalation contacts."),
    ],
]
DEMO_BEFORE = [
    *BEFORE,
    [
        ("7. Backup controls", "Operators must encrypt backup archives with approved keys. The recovery team must test restoration monthly and record the results. Administrators must revoke expired backup credentials at the end of each quarter."),
        ADVANCED_BEFORE[2][1],
        ("9. Maintenance schedule", "The facility posts planned maintenance dates on the public calendar."),
        ("10. Contact update", ADVANCED_BEFORE[2][2][1]),
    ],
]
DEMO_AFTER = [
    *AFTER,
    [
        ADVANCED_AFTER[2][0],
        ("8. Maintenance schedule", DEMO_BEFORE[2][2][1]),
        ("9. Recovery testing", ADVANCED_AFTER[2][1][1]),
        ("10. Credential review", "Administrators must revoke expired backup credentials at the end of each quarter."),
        ("11. Vendor transition", ADVANCED_AFTER[2][2][1]),
    ],
]


def write_pdf(target: Path, pages: list[list[tuple[str, str]]]):
    pdf = canvas.Canvas(str(target), pagesize=LETTER, invariant=True)
    pdf.setTitle("Vendor access policy - synthetic example")
    for index, clauses in enumerate(pages, 1):
        y = 715
        for title, body in clauses:
            pdf.setFont("Helvetica-Bold", 13)
            pdf.drawString(64, y, title)
            y -= 22
            pdf.setFont("Helvetica", 11)
            for line in wrap(body, width=83):
                pdf.drawString(64, y, line)
                y -= 16
            y -= 24
        pdf.setFont("Helvetica", 9)
        pdf.drawString(64, 38, f"Page {index} of {len(pages)}")
        pdf.showPage()
    pdf.save()


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    write_pdf(root / "before.pdf", DEMO_BEFORE)
    write_pdf(root / "after.pdf", DEMO_AFTER)
