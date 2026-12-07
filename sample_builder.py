"""Generates a valid multi-page selectable-text sample customer PDF inside Task 4/samples."""

from __future__ import annotations

from pathlib import Path


def _escape_pdf_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


CUSTOMER_SLA_PAGES: list[tuple[str, list[str]]] = [
    (
        "ApexCloud Customer Service Agreement & SLA Handbook - Page 1",
        [
            "Document ID: POL-CUST-2026 | Effective Date: January 1, 2026",
            "Section 1: Overview and Scope",
            "This handbook governs all Enterprise and Growth Tier customer subscriptions",
            "for the ApexCloud Managed Document Platform.",
            "1.1 Onboarding Timeline: Standard workspace provisioning completes within",
            "2 business days of contract signature. Dedicated SSO setup takes up to 5 business days.",
            "1.2 Data Residency: Customer documents may be pinned to US-East (Virginia),",
            "EU-Central (Frankfurt), or AP-South (Mumbai) storage regions upon request.",
            "1.3 Customer Support Hours: Growth plans include Monday-Friday 8 AM to 8 PM UTC.",
            "Enterprise plans include 24/7/365 live engineering support.",
        ],
    ),
    (
        "ApexCloud Customer Service Agreement & SLA Handbook - Page 2",
        [
            "Section 2: Uptime Guarantee and Service Credits",
            "2.1 Monthly Uptime SLA: ApexCloud guarantees 99.95% monthly availability for",
            "Enterprise Tier APIs and 99.90% monthly availability for Growth Tier workspaces.",
            "2.2 Scheduled Maintenance: Planned maintenance windows occur Sundays between",
            "02:00 and 04:00 UTC with at least 72 hours advance email notice.",
            "2.3 Service Credit Schedule:",
            "- Monthly uptime 99.50% to 99.94%: 10% credit of monthly subscription fee.",
            "- Monthly uptime 99.00% to 99.49%: 25% credit of monthly subscription fee.",
            "- Monthly uptime below 99.00%: 50% credit of monthly subscription fee.",
            "Credit claims must be submitted to billing@apexcloud.example within 15 days.",
        ],
    ),
    (
        "ApexCloud Customer Service Agreement & SLA Handbook - Page 3",
        [
            "Section 3: Incident Severity Levels and Response Times",
            "3.1 P1 (Critical Production Outage): Complete service unavailability or data loss risk.",
            "Initial response SLA is 15 minutes for Enterprise and 1 hour for Growth.",
            "3.2 P2 (Major Degradation): Core document indexing or Q&A latency exceeds 10 seconds.",
            "Initial response SLA is 1 hour for Enterprise and 4 business hours for Growth.",
            "3.3 P3 (Minor Issue): Non-blocking UI defect or documentation question.",
            "Initial response SLA is 1 business day.",
            "3.4 Escalation Contact: Unresolved P1 tickets escalate automatically after 60 minutes",
            "to the Vice President of Site Reliability Engineering at sre-escalation@apexcloud.example.",
        ],
    ),
    (
        "ApexCloud Customer Service Agreement & SLA Handbook - Page 4",
        [
            "Section 4: Billing, Refunds, and Data Retention",
            "4.1 Billing Cycle: Annual contracts are billed upfront with Net 30 payment terms.",
            "Monthly plans are billed on the 1st of each calendar month.",
            "4.2 Refund Policy: New annual customers may request a full 100% refund within",
            "30 calendar days of initial activation by emailing cancellations@apexcloud.example.",
            "After 30 days, annual contracts are non-refundable for the remaining term.",
            "4.3 Cancellation & Data Export: Customers may export all uploaded PDFs and vector",
            "metadata in JSON/ZIP format during a 45-day grace period following cancellation.",
            "After 45 days, all customer files and embeddings are permanently purged using AES-256",
            "cryptographic erasure.",
        ],
    ),
]


def ensure_sample_pdf(target_path: Path) -> Path:
    """Create the multi-page customer SLA handbook PDF if missing."""
    if target_path.exists() and target_path.stat().st_size > 500:
        return target_path

    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    page_obj_ids: list[int] = []

    for title, body_lines in CUSTOMER_SLA_PAGES:
        content_lines = [
            "BT",
            "/F1 14 Tf",
            "54 750 Td",
            f"({_escape_pdf_text(title)}) Tj",
            "/F1 10.5 Tf",
            "0 -26 Td",
        ]
        for line in body_lines:
            content_lines.append(f"({_escape_pdf_text(line)}) Tj")
            content_lines.append("0 -16 Td")
        content_lines.append("ET")
        stream_bytes = "\n".join(content_lines).encode("latin-1", errors="replace")

        content_id = len(objects) + 1
        objects.append(
            f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"\nendstream"
        )
        page_id = len(objects) + 1
        page_obj_ids.append(page_id)
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>".encode("ascii")
        )

    kids_str = " ".join(f"{pid} 0 R" for pid in page_obj_ids)
    objects[1] = f"<< /Type /Pages /Kids [{kids_str}] /Count {len(page_obj_ids)} >>".encode("ascii")

    pdf_chunks: list[bytes] = [b"%PDF-1.4\n"]
    offsets: list[int] = [0]
    for idx, obj in enumerate(objects, start=1):
        offsets.append(sum(len(c) for c in pdf_chunks))
        pdf_chunks.append(f"{idx} 0 obj\n".encode("ascii") + obj + b"\nendobj\n")

    xref_offset = sum(len(c) for c in pdf_chunks)
    xref_lines = [f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii")]
    for off in offsets[1:]:
        xref_lines.append(f"{off:010d} 00000 n \n".encode("ascii"))

    trailer = (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    ).encode("ascii")

    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_bytes(b"".join(pdf_chunks + xref_lines + [trailer]))
    return target_path
