#!/usr/bin/env python
"""Convert PPTX/DOCX files to PDF and ingest all documents.

Usage:
    python scripts/convert_and_ingest.py [--collection sanitary-ware]
"""

import argparse
import subprocess
import sys
from pathlib import Path


def convert_pptx_to_pdf(pptx_path: Path, output_dir: Path) -> Path:
    """Convert PPTX to PDF using LibreOffice."""
    pdf_name = pptx_path.stem + ".pdf"
    pdf_path = output_dir / pdf_name
    
    if pdf_path.exists():
        print(f"  [SKIP] PDF already exists: {pdf_path.name}")
        return pdf_path
    
    print(f"  [CONVERT] {pptx_path.name} → {pdf_name}")
    
    try:
        result = subprocess.run(
            [
                "libreoffice",
                "--headless",
                "--convert-to", "pdf",
                "--outdir", str(output_dir),
                str(pptx_path)
            ],
            capture_output=True,
            text=True,
            timeout=120
        )
        
        if result.returncode == 0 and pdf_path.exists():
            print(f"  [OK] Converted successfully")
            return pdf_path
        else:
            print(f"  [ERROR] Conversion failed: {result.stderr}")
            return None
            
    except FileNotFoundError:
        print("  [ERROR] LibreOffice not found. Install with: sudo apt install libreoffice")
        return None
    except subprocess.TimeoutExpired:
        print("  [ERROR] Conversion timed out")
        return None


def convert_docx_to_pdf(docx_path: Path, output_dir: Path) -> Path:
    """Convert DOCX to PDF using LibreOffice."""
    pdf_name = docx_path.stem + ".pdf"
    pdf_path = output_dir / pdf_name
    
    if pdf_path.exists():
        print(f"  [SKIP] PDF already exists: {pdf_path.name}")
        return pdf_path
    
    print(f"  [CONVERT] {docx_path.name} → {pdf_name}")
    
    try:
        result = subprocess.run(
            [
                "libreoffice",
                "--headless",
                "--convert-to", "pdf",
                "--outdir", str(output_dir),
                str(docx_path)
            ],
            capture_output=True,
            text=True,
            timeout=120
        )
        
        if result.returncode == 0 and pdf_path.exists():
            print(f"  [OK] Converted successfully")
            return pdf_path
        else:
            print(f"  [ERROR] Conversion failed: {result.stderr}")
            return None
            
    except FileNotFoundError:
        print("  [ERROR] LibreOffice not found. Install with: sudo apt install libreoffice")
        return None
    except subprocess.TimeoutExpired:
        print("  [ERROR] Conversion timed out")
        return None


def main():
    parser = argparse.ArgumentParser(description="Convert and ingest documents")
    parser.add_argument(
        "--collection", "-c",
        default="sanitary-ware",
        help="Collection name (default: sanitary-ware)"
    )
    parser.add_argument(
        "--force", "-f",
        action="store_true",
        help="Force re-processing"
    )
    args = parser.parse_args()
    
    project_root = Path(__file__).parent.parent
    docs_dir = project_root / "data" / "documents"
    
    print("=" * 60)
    print("  Document Conversion and Ingestion")
    print("=" * 60)
    print()
    
    print("[Step 1] Converting PPTX/DOCX files to PDF...")
    print()
    
    converted_files = []
    
    pptx_files = list(docs_dir.glob("*.pptx"))
    for pptx_file in pptx_files:
        print(f"Processing: {pptx_file.name}")
        pdf_path = convert_pptx_to_pdf(pptx_file, docs_dir)
        if pdf_path:
            converted_files.append(pdf_path)
    
    docx_files = list(docs_dir.glob("*.docx"))
    for docx_file in docx_files:
        print(f"Processing: {docx_file.name}")
        pdf_path = convert_docx_to_pdf(docx_file, docs_dir)
        if pdf_path:
            converted_files.append(pdf_path)
    
    print()
    print(f"Converted {len(converted_files)} files")
    print()
    
    print("[Step 2] Ingesting all PDF files...")
    print()
    
    ingest_cmd = [
        str(project_root / ".venv" / "bin" / "python"),
        str(project_root / "scripts" / "ingest.py"),
        "--path", str(docs_dir),
        "--collection", args.collection,
        "--verbose"
    ]
    
    if args.force:
        ingest_cmd.append("--force")
    
    print(f"Running: {' '.join(ingest_cmd)}")
    print()
    
    result = subprocess.run(ingest_cmd, cwd=str(project_root))
    
    print()
    if result.returncode == 0:
        print("=" * 60)
        print("  ✓ All done!")
        print("=" * 60)
        print()
        print(f"Collection: {args.collection}")
        print(f"Access: https://cande-ai.com")
    else:
        print("=" * 60)
        print("  ✗ Ingestion failed")
        print("=" * 60)
        sys.exit(1)


if __name__ == "__main__":
    main()
