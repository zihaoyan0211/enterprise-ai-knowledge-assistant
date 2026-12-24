from pathlib import Path

import pymupdf

from docx import Document


output = Path("data/demo")

output.mkdir(
    parents=True,
    exist_ok=True,
)


def create_pdf():

    path = output / "employee_handbook.pdf"

    pages = [
        (
            "Employee Benefits",
            "Full-time employees receive 15 days "
            "of annual paid vacation."
        ),
        (
            "Sick Leave Policy",
            "Employees receive 10 days of paid "
            "sick leave per year."
        ),
        (
            "Training Policy",
            "Employees have an annual professional "
            "development budget of $1500."
        ),
    ]

    with pymupdf.open() as pdf:

        for title, content in pages:

            page = pdf.new_page()

            page.insert_text(
                (72, 72),
                title,
                fontsize=18,
            )

            page.insert_textbox(
                pymupdf.Rect(72, 110, 520, 400),
                content,
                fontsize=12,
            )

        pdf.save(str(path))

    print(f"Created: {path}")


def create_docx():

    path = output / "remote_work_policy.docx"

    document = Document()

    document.add_heading(
        "Remote Work Policy",
        level=1,
    )

    document.add_paragraph(
        "Full-time employees may work remotely "
        "two days per week."
    )

    document.add_heading(
        "Approval Process",
        level=2,
    )

    document.add_paragraph(
        "Remote work arrangements require "
        "manager approval."
    )

    document.save(path)

    print(f"Created: {path}")


if __name__ == "__main__":

    create_pdf()

    create_docx()