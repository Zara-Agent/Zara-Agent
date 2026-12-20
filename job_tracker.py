#!/usr/bin/env python3
"""
Job Application Tracker
Simple CLI tool to track job applications in a CSV file.
"""

import csv
import os
import sys
from datetime import datetime
from pathlib import Path

CSV_FILE = Path("job_applications.csv")


def init_csv():
    """Create CSV with headers if it doesn't exist."""
    if not CSV_FILE.exists():
        with open(CSV_FILE, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Company", "Role", "Date Applied", "Status"])


def list_applications():
    """Display all applications."""
    if not CSV_FILE.exists():
        print("No applications tracked yet.")
        return

    with open(CSV_FILE, "r") as f:
        reader = csv.reader(f)
        rows = list(reader)

    if len(rows) <= 1:
        print("No applications tracked yet.")
        return

    # Print header
    print(f"\n{'Company':<20} {'Role':<25} {'Date Applied':<12} {'Status':<15}")
    print("-" * 75)

    # Print rows
    for row in rows[1:]:
        company, role, date, status = row
        print(f"{company:<20} {role:<25} {date:<12} {status:<15}")
    print()


def add_application(company, role, status="Applied"):
    """Add a new job application."""
    init_csv()
    date_applied = datetime.now().strftime("%Y-%m-%d")

    with open(CSV_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([company, role, date_applied, status])

    print(f"Added: {company} - {role} ({status})")


def update_status(company, new_status):
    """Update status for a company (matches first occurrence)."""
    if not CSV_FILE.exists():
        print("No applications to update.")
        return False

    with open(CSV_FILE, "r") as f:
        rows = list(csv.reader(f))

    found = False
    for i, row in enumerate(rows):
        if i == 0:
            continue  # Skip header
        if row[0].lower() == company.lower():
            old_status = row[3]
            row[3] = new_status
            print(f"Updated {company}: {old_status} -> {new_status}")
            found = True
            break

    if not found:
        print(f"Company '{company}' not found.")
        return False

    with open(CSV_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(rows)

    return True


def main():
    if len(sys.argv) < 2:
        print("Usage:")
        print(f"  python {sys.argv[0]} list")
        print(f"  python {sys.argv[0]} add <company> <role> [status]")
        print(f"  python {sys.argv[0]} update <company> <new_status>")
        print("\nExamples:")
        print(f'  python {sys.argv[0]} add "Google" "Software Engineer"')
        print(f'  python {sys.argv[0]} update "Google" "Interview Scheduled"')
        sys.exit(1)

    command = sys.argv[1].lower()

    if command == "list":
        list_applications()

    elif command == "add":
        if len(sys.argv) < 4:
            print("Error: 'add' requires company and role.")
            sys.exit(1)
        company = sys.argv[2]
        role = sys.argv[3]
        status = sys.argv[4] if len(sys.argv) > 4 else "Applied"
        add_application(company, role, status)

    elif command == "update":
        if len(sys.argv) < 4:
            print("Error: 'update' requires company and new_status.")
            sys.exit(1)
        company = sys.argv[2]
        new_status = sys.argv[3]
        update_status(company, new_status)

    else:
        print(f"Unknown command: {command}")
        sys.exit(1)


if __name__ == "__main__":
    main()
