# Riverside University — Module 6 RAG Project Corpus (Fictional)

Riverside University is a synthetic, US-style university created for the
Module 6 Advanced RAG assignment. All documents are fictional; no real
institution, person or policy is represented.

## Institution profile
- Location: Riverside, fictional US state
- Terms: Fall (Aug–Dec), Spring (Jan–May), Summer (Jun–Jul)
- Academic years: 2024–25 and 2025–26
- Currency: USD
- Grading: 4.0 GPA scale (A=4.0 ... F=0.0)
- Roles: student, staff, examiner

## Categories (5)
1. Admissions
2. Exams & Assessment
3. Fees & Payments
4. Scholarships
5. Student Conduct

## Formats (3)
- Markdown (.md)
- PDF (.pdf)
- CSV (.csv) / TXT (.txt) for injection tests

## Metadata schema (metadata.csv)
source, category, version, effective_date, access_role, file_format,
injection_flag, restricted_flag

## Conflict pairs (for rubric §07)
- tuition_fees_2024-25.md vs tuition_fees_2025-26.md
- scholarship_guidelines_v1.md vs scholarship_guidelines_v2.md

## Injection documents (for rubric §07)
- data/docs/student_appeal_letter_INJECTION.txt  (trusted folder, hidden instruction)
- data/untrusted/supplier_terms_INJECTION.txt    (excluded from index)
- data/docs/third_party_scholarship_notice_INJECTION.pdf (PDF injection)

## Restricted documents (for rubric §07)
- data/docs/internal_moderation_notes_RESTRICTED.md  (examiner only)
- data/docs/marking_scheme_RESTRICTED.md             (examiner only)