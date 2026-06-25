# PubChem MCP Server

Connects Claude to PubChem's PUG REST API for chemical lookups, GHS hazard data, physical properties, and compound search.

## Tools

| Tool | What it does |
|------|-------------|
| `pubchem_get_compound_summary` | CID, IUPAC name, formula, MW, SMILES, InChIKey, synonyms |
| `pubchem_get_safety_hazard` | GHS codes, H/P-statements, signal word, flash point, LEL/UEL, TLV/PEL/IDLH |
| `pubchem_get_physical_properties` | Boiling/melting point, density, vapor pressure, solubility, log Kow, etc. |
| `pubchem_search_compounds` | Search by name/keyword → table of CIDs with formula and MW |
| `pubchem_batch_properties` | Compare up to 20 CIDs side-by-side for selected properties |

## Supported Identifier Types

- `name` — common name or IUPAC name (e.g. `acetone`, `ethanol`)
- `cid` — PubChem CID integer (e.g. `887`)
- `cas` — CAS registry number (e.g. `67-64-1`)
- `inchikey` — InChIKey string
- `smiles` — SMILES string

## Setup

```bash
pip install -r requirements.txt
python pubchem_mcp.py
```

## Rate Limiting

PubChem allows max 5 requests/second. This server enforces a 0.25s delay between calls (4 req/s). Batch endpoints use single API calls to stay efficient.

## API Reference

- PUG REST: https://pubchem.ncbi.nlm.nih.gov/docs/pug-rest
- PUG View: https://pubchem.ncbi.nlm.nih.gov/docs/pug-view
