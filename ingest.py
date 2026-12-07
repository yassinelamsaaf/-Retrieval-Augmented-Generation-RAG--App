
from pypdf import PdfReader


def chunks(text, size=160, overlap=32):
    """
    Split text into word-based chunks.
    Each chunk contains 160 words.
    The next chunk repeats the previous 32 words.
    """

    words = text.split()

    if not words:
        return []

    result = []
    start = 0

    while start < len(words):
        end = start + size

        passage = " ".join(words[start:end])
        result.append(passage)

        if end >= len(words):
            break

        start = end - overlap

    return result


def ingest_pdf(pdf_path):
    """
    Extract text from each PDF page.
    Preserve the physical page number.
    """

    reader = PdfReader(pdf_path)

    rows = []
    filename = pdf_path.split("/")[-1].split("\\")[-1]

    for page_number, page in enumerate(reader.pages, 1):

        text = page.extract_text() or ""

        for passage in chunks(text):

            rows.append({
                "filename": filename,
                "page": page_number,
                "text": passage
            })

    return rows


if __name__ == "__main__":

    pdf_path = "attention.pdf"

    passages = ingest_pdf(pdf_path)

    print("PDF successfully processed!")
    print("Total passages:", len(passages))

    for passage in passages[:3]:

        print("\n--------------------")
        print("Filename:", passage["filename"])
        print("Page:", passage["page"])
        print("Text:", passage["text"][:200])
