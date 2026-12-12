
# Ground-truth financial table
# Source: HM Treasury Annual Report & Accounts 2024-25
# Physical PDF page: 143
# Printed page number: 142
#
# Values are transcribed from the original rendered PDF page.
# Parentheses and dash symbols are preserved.

SOURCE = {
    "document": "HM Treasury Annual Report & Accounts 2024-25",
    "physical_pdf_page": 143,
    "printed_page": 142,
    "unit": "£m",
}

COLUMNS = [
    "2024-25 Core Department and Agencies",
    "2024-25 Departmental Group",
    "2023-24 Core Department and Agencies (Restated)",
    "2023-24 Departmental Group (Restated)",
]

GROUND_TRUTH = [
    {
        "description": "Income from sales of goods and services",
        "note": "2",
        "values": ["(48)", "(48)", "(47)", "(47)"],
    },
    {
        "description": "Other operating income",
        "note": "3",
        "values": ["(286)", "(538)", "(228)", "(598)"],
    },
    {
        "description": "Total operating income",
        "note": None,
        "values": ["(334)", "(586)", "(275)", "(645)"],
    },
    {
        "description": "Staff costs",
        "note": "5",
        "values": ["211", "313", "209", "297"],
    },
    {
        "description": "Operating costs",
        "note": "6",
        "values": ["2,070", "2,081", "319", "331"],
    },
    {
        "description": "Movement in provisions",
        "note": "19",
        "values": ["652", "833", "(820)", "(651)"],
    },
    {
        "description": "Total operating expenditure",
        "note": None,
        "values": ["2,933", "3,227", "(292)", "(23)"],
    },
    {
        "description": "Net operating costs/(income) before financing",
        "note": None,
        "values": ["2,599", "2,641", "(567)", "(668)"],
    },
    {
        "description": "Finance income",
        "note": "4",
        "values": ["(286)", "(561)", "(621)", "(816)"],
    },
    {
        "description": "Finance expense",
        "note": "4",
        "values": ["8", "100", "(14)", "3"],
    },
    {
        "description": "Revaluation of financial assets and liabilities",
        "note": "14",
        "values": ["34,456", "34,297", "40,061", "39,831"],
    },
    {
        "description": "Net expenditure before tax",
        "note": None,
        "values": ["36,777", "36,477", "38,859", "38,350"],
    },
    {
        "description": "Taxation",
        "note": None,
        "values": ["—", "56", "—", "95"],
    },
    {
        "description": "Total net expenditure after tax",
        "note": None,
        "values": ["36,777", "36,533", "38,859", "38,445"],
    },
    {
        "description": "Net (gain)/loss on assets recognised in reserves",
        "note": "SoCTE",
        "values": ["(3,175)", "(3,240)", "(89)", "(80)"],
    },
    {
        "description": "Actuarial (gain)/loss on pension scheme liabilities",
        "note": "SoCTE",
        "values": ["—", "(7)", "—", "69"],
    },
    {
        "description": "Total other comprehensive net (income)/expenditure",
        "note": None,
        "values": ["(3,175)", "(3,247)", "(89)", "(11)"],
    },
    {
        "description": "Net comprehensive expenditure for the year",
        "note": None,
        "values": ["33,602", "33,286", "38,770", "38,434"],
    },
]
