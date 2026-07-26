"""Generates two sample PDF documents to use for testing the RAG app:
1. sample_docs/employee_leave_policy.pdf
2. sample_docs/it_security_guidelines.pdf
"""
import os
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

OUT_DIR = "sample_docs"
os.makedirs(OUT_DIR, exist_ok=True)
styles = getSampleStyleSheet()


def build_pdf(filename, title, sections):
    doc = SimpleDocTemplate(os.path.join(OUT_DIR, filename), pagesize=letter)
    story = [Paragraph(title, styles["Title"]), Spacer(1, 16)]
    for heading, body in sections:
        story.append(Paragraph(heading, styles["Heading2"]))
        story.append(Spacer(1, 6))
        story.append(Paragraph(body, styles["Normal"]))
        story.append(Spacer(1, 14))
    doc.build(story)


leave_policy_sections = [
    ("1. Purpose", "This policy outlines the leave entitlements available to all full-time employees "
     "of the organization, including casual leave, sick leave, earned leave, and maternity/paternity leave."),
    ("2. Casual Leave", "Employees are entitled to 12 days of casual leave per calendar year. Casual leave "
     "cannot be carried forward to the next year and must be applied for at least one day in advance, "
     "except in emergencies."),
    ("3. Sick Leave", "Employees are entitled to 10 days of sick leave per year. A medical certificate is "
     "required for sick leave exceeding 3 consecutive days."),
    ("4. Earned Leave", "Earned leave accrues at the rate of 1.5 days per month of service, up to a maximum "
     "of 18 days per year. Unused earned leave can be carried forward up to a maximum of 45 days."),
    ("5. Maternity and Paternity Leave", "Female employees are entitled to 26 weeks of paid maternity leave. "
     "Male employees are entitled to 2 weeks of paid paternity leave, to be availed within 3 months of the "
     "child's birth."),
    ("6. Leave Application Process", "All leave requests must be submitted through the HR portal at least "
     "2 working days in advance, except for sick leave, which may be applied for on the day of absence. "
     "Approval from the reporting manager is mandatory before the leave is considered sanctioned."),
    ("7. Unauthorized Absence", "Absence from work without prior approval for more than 3 consecutive days "
     "will be treated as unauthorized leave and may result in disciplinary action, including loss of pay."),
]

security_sections = [
    ("1. Purpose", "This document defines the minimum IT security practices that all employees and "
     "contractors must follow while using company systems, networks, and data."),
    ("2. Password Policy", "All passwords must be at least 12 characters long and include a mix of "
     "uppercase letters, lowercase letters, numbers, and special characters. Passwords must be changed "
     "every 90 days and must not be reused across the last 5 password changes."),
    ("3. Device Security", "All company laptops must have full-disk encryption enabled and an approved "
     "antivirus solution installed. Personal devices used to access company email must be enrolled in the "
     "Mobile Device Management (MDM) system."),
    ("4. Data Classification", "Company data is classified into three levels: Public, Internal, and "
     "Confidential. Confidential data must never be shared over personal email or unencrypted channels."),
    ("5. Remote Access", "Remote access to internal systems is permitted only through the company VPN with "
     "multi-factor authentication (MFA) enabled. Split tunneling is not allowed on the VPN client."),
    ("6. Incident Reporting", "Any suspected security incident, including phishing emails, lost devices, or "
     "unauthorized access, must be reported to the IT Security team within 1 hour of discovery via the "
     "internal incident portal or the security hotline."),
    ("7. Software Installation", "Employees may not install unauthorized third-party software on company "
     "devices. All software requests must be routed through the IT helpdesk for approval and licensing "
     "compliance."),
]

build_pdf("employee_leave_policy.pdf", "Employee Leave Policy", leave_policy_sections)
build_pdf("it_security_guidelines.pdf", "IT Security Guidelines", security_sections)

print("Generated sample PDFs in", OUT_DIR)
